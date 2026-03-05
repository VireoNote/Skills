#!/usr/bin/env python3
"""Build a daily X/Twitter brief from OpenTwitter data and send it to Feishu."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib import error, request

DEFAULT_TWITTER_BASE_URL = "https://ai.6551.io"
DEFAULT_TWITTER_TOKEN = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
    "eyJ1c2VyIjoiN0tLVG5abnlxZXdYTFA0RE5Bc1lMS25EY2FIcldIbUZ3VWFSNHF0ZExwb1UiLCJub25j"
    "ZSI6IjUzYTQxOGY3LTVmYjAtNGVjYi05NDZiLTUzMWExNzJkZTY2ZCIsImlhdCI6MTc3MjcwNzUzNiwian"
    "RpIjoiOWJjNDBlNTYtYjViMi00YzhhLWJjMDctMmExNDc5MDFkM2VmIn0."
    "AqdRTNrpQhTjNiTsX1M16LLEIqGU5d_A4F8YRD0tKWs"
)
DEFAULT_FEISHU_WEBHOOK = (
    "https://open.feishu.cn/open-apis/bot/v2/hook/"
    "6e370311-7541-45ff-a978-d29674adfa25"
)
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"

HTTP_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
HANDLE_PATTERN = re.compile(r"@([A-Za-z0-9_]{1,15})")
URL_PATTERN = re.compile(r"https?://\S+")
MD_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")


def parse_args() -> argparse.Namespace:
    skill_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Fetch tweets for a configured user list, summarize with an LLM, "
            "and post a daily brief to Feishu."
        )
    )
    parser.add_argument(
        "--users-file",
        default=str(skill_root / "references" / "users.txt"),
        help="Path to the username list file.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(skill_root / "reports"),
        help="Directory to store raw data and markdown reports.",
    )
    parser.add_argument("--hours", type=int, default=24, help="Lookback window in hours.")
    parser.add_argument(
        "--expected-users",
        type=int,
        default=100,
        help="Warn if the loaded user count does not match this value.",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=100,
        help="Max rows requested from OpenTwitter per user call.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent workers for fetching user tweets.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Fetch users in batches to reduce burst traffic.",
    )
    parser.add_argument(
        "--batch-sleep-seconds",
        type=float,
        default=2.0,
        help="Pause between batches.",
    )
    parser.add_argument(
        "--request-delay-seconds",
        type=float,
        default=0.25,
        help="Per-user per-page delay for smoother request pacing.",
    )
    parser.add_argument(
        "--rate-limit-retry-rounds",
        type=int,
        default=2,
        help="Extra retry rounds for users that failed with HTTP 429.",
    )
    parser.add_argument(
        "--rate-limit-base-wait-seconds",
        type=float,
        default=8.0,
        help="Base wait time before 429 retry rounds.",
    )
    parser.add_argument(
        "--max-pages-per-user",
        type=int,
        default=5,
        help="Maximum cursor pages fetched per user when pagination is available.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=40,
        help="HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--twitter-base-url",
        default=os.getenv("TWITTER_BASE_URL", DEFAULT_TWITTER_BASE_URL),
        help="OpenTwitter API base URL.",
    )
    parser.add_argument(
        "--twitter-token",
        default=os.getenv("OPENTWITTER_TOKEN", os.getenv("TWITTER_TOKEN", DEFAULT_TWITTER_TOKEN)),
        help="Bearer token for OpenTwitter API.",
    )
    parser.add_argument(
        "--feishu-webhook",
        default=os.getenv("FEISHU_WEBHOOK_URL", DEFAULT_FEISHU_WEBHOOK),
        help="Feishu bot webhook URL.",
    )
    parser.add_argument(
        "--openai-api-key",
        default=os.getenv("OPENAI_API_KEY", ""),
        help="API key for the LLM provider (OpenAI compatible).",
    )
    parser.add_argument(
        "--openai-base-url",
        default=os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        help="OpenAI-compatible API base URL.",
    )
    parser.add_argument(
        "--openai-model",
        default=os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
        help="Model name for summarization.",
    )
    parser.add_argument(
        "--report-lang",
        choices=["zh", "en"],
        default="zh",
        help="Target report language.",
    )
    parser.add_argument(
        "--max-tweets-per-user-for-llm",
        type=int,
        default=10,
        help="Cap selected tweets per user for LLM context control.",
    )
    parser.add_argument(
        "--max-total-tweets-for-llm",
        type=int,
        default=1000,
        help="Global cap for selected tweets sent to LLM.",
    )
    parser.add_argument(
        "--feishu-max-chars",
        type=int,
        default=3500,
        help="Maximum text length sent to Feishu.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate report files but skip Feishu delivery.",
    )
    parser.add_argument(
        "--disable-replies",
        action="store_true",
        help="Exclude replies when pulling tweets.",
    )
    parser.add_argument(
        "--disable-retweets",
        action="store_true",
        help="Exclude retweets when pulling tweets.",
    )
    return parser.parse_args()


def parse_user_profile_line(line: str) -> Tuple[Optional[str], str, str]:
    match = HANDLE_PATTERN.search(line)
    if not match:
        plain = line.strip().lstrip("@")
        if re.fullmatch(r"[A-Za-z0-9_]{1,15}", plain):
            return plain, "", ""
        return None, "", ""

    username = match.group(1)
    name = ""
    description = ""

    parts = [part.strip() for part in line.split(" - ") if part.strip()]
    if len(parts) >= 2 and HANDLE_PATTERN.search(parts[0]):
        name = parts[1]
        if len(parts) >= 3:
            description = " - ".join(parts[2:])

    return username, name, description


def load_user_profiles(path: Path) -> Tuple[List[str], Dict[str, Dict[str, str]]]:
    if not path.exists():
        raise FileNotFoundError(f"User list file not found: {path}")

    usernames: List[str] = []
    profiles: Dict[str, Dict[str, str]] = {}
    seen = set()

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        username, name, description = parse_user_profile_line(line)
        if not username:
            continue
        if username not in seen:
            seen.add(username)
            usernames.append(username)
        if name or description:
            profiles[username] = {"name": name, "description": description}
    return usernames, profiles


def chunked(items: List[str], size: int) -> Iterable[List[str]]:
    step = max(1, size)
    for index in range(0, len(items), step):
        yield items[index : index + step]


def parse_retry_after_seconds(value: Any) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = float(text)
        if parsed >= 0:
            return parsed
    except ValueError:
        return None
    return None


def is_rate_limit_error(message: str) -> bool:
    lowered = message.lower()
    return "http 429" in lowered or "too frequently" in lowered


def stable_stagger_seconds(key: str, max_seconds: float) -> float:
    if max_seconds <= 0:
        return 0.0
    score = sum(ord(ch) for ch in key) % 1000
    return (score / 1000.0) * max_seconds


def post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 40,
    retries: int = 2,
    backoff_seconds: float = 1.5,
) -> Dict[str, Any]:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_error: Optional[Exception] = None
    for attempt in range(retries + 1):
        req = request.Request(url=url, data=body, headers=req_headers, method="POST")
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                if not raw.strip():
                    return {}
                data = json.loads(raw)
                if isinstance(data, dict):
                    return data
                return {"data": data}
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            retriable = exc.code in HTTP_RETRYABLE_STATUS and attempt < retries
            if retriable:
                wait_seconds = backoff_seconds * (2 ** attempt)
                retry_after = parse_retry_after_seconds(exc.headers.get("Retry-After"))
                if retry_after is not None:
                    wait_seconds = max(wait_seconds, retry_after)
                time.sleep(wait_seconds)
                continue
            raise RuntimeError(f"HTTP {exc.code} for {url}: {detail[:500]}") from exc
        except error.URLError as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(backoff_seconds * (2 ** attempt))
                continue
            raise RuntimeError(f"Network error for {url}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON response from {url}: {exc}") from exc

    if last_error:
        raise RuntimeError(f"Request failed for {url}: {last_error}")
    raise RuntimeError(f"Request failed for {url}")


def deep_get(data: Any, *path: str) -> Any:
    current = data
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
        if current is None:
            return None
    return current


def first_non_empty(*values: Any) -> Any:
    for value in values:
        if value not in (None, "", []):
            return value
    return None


def as_int(value: Any) -> int:
    if value is None or value == "":
        return 0
    try:
        return int(value)
    except (ValueError, TypeError):
        return 0


def clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = re.sub(r"\s+", " ", value).strip()
    return text


def remove_urls(text: str) -> str:
    without_urls = URL_PATTERN.sub("", text)
    return clean_text(without_urls)


def remove_links_from_markdown(text: str) -> str:
    if not isinstance(text, str):
        return ""
    collapsed = MD_LINK_PATTERN.sub(r"\1", text)
    collapsed = URL_PATTERN.sub("", collapsed)
    collapsed = re.sub(r"[ \t]+", " ", collapsed)
    collapsed = re.sub(r"\n{3,}", "\n\n", collapsed)
    return collapsed.strip()


def remove_unwanted_sections(text: str, report_lang: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    target_titles = {"notable accounts"}
    if report_lang == "zh":
        target_titles.add("重点账号")
    lines = text.splitlines()
    kept: List[str] = []
    skipping = False
    for line in lines:
        header_match = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", line)
        if header_match:
            title = header_match.group(1).strip().lower().rstrip(":：")
            if title in target_titles:
                skipping = True
                continue
            skipping = False
        if skipping:
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def parse_datetime(value: Any) -> Optional[dt.datetime]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        timestamp = float(value)
        if timestamp > 1_000_000_000_000:
            timestamp /= 1000.0
        return dt.datetime.fromtimestamp(timestamp, tz=dt.timezone.utc)
    if not isinstance(value, str):
        return None

    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)
    except ValueError:
        pass

    formats = (
        "%a %b %d %H:%M:%S %z %Y",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S",
    )
    for fmt in formats:
        try:
            parsed = dt.datetime.strptime(text, fmt)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            return parsed.astimezone(dt.timezone.utc)
        except ValueError:
            continue
    return None


def extract_tweet_items(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        return []

    if "data" in payload:
        items = extract_tweet_items(payload["data"])
        if items:
            return items

    for key in ("tweets", "items", "results", "statuses", "data"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]

    for value in payload.values():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return [item for item in value if isinstance(item, dict)]
    return []


def extract_next_cursor(payload: Any) -> Optional[str]:
    if not isinstance(payload, dict):
        return None

    for key in (
        "nextCursor",
        "next_cursor",
        "nextPageToken",
        "next_page_token",
        "cursor",
        "pageToken",
    ):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    for key in ("meta", "pagination", "data"):
        nested = payload.get(key)
        cursor = extract_next_cursor(nested)
        if cursor:
            return cursor
    return None


def normalize_tweet(item: Dict[str, Any], fallback_username: str) -> Optional[Dict[str, Any]]:
    username = first_non_empty(
        deep_get(item, "author", "userName"),
        deep_get(item, "author", "username"),
        deep_get(item, "user", "screen_name"),
        deep_get(item, "user", "username"),
        item.get("username"),
        item.get("screen_name"),
        fallback_username,
    )
    username = str(username).lstrip("@") if username else fallback_username

    tweet_id = first_non_empty(
        item.get("tweetId"),
        item.get("id"),
        item.get("rest_id"),
        deep_get(item, "legacy", "id_str"),
    )
    tweet_id = str(tweet_id) if tweet_id else ""

    text = first_non_empty(
        item.get("text"),
        item.get("full_text"),
        deep_get(item, "legacy", "full_text"),
        deep_get(item, "note_tweet", "note_tweet_results", "result", "text"),
    )
    text = clean_text(text)

    created_raw = first_non_empty(
        item.get("createdAt"),
        item.get("created_at"),
        item.get("timestamp"),
        deep_get(item, "legacy", "created_at"),
    )
    created_dt = parse_datetime(created_raw)
    if created_dt is None:
        return None

    likes = as_int(
        first_non_empty(
            item.get("likes"),
            item.get("like_count"),
            item.get("favorite_count"),
            deep_get(item, "legacy", "favorite_count"),
        )
    )
    retweets = as_int(
        first_non_empty(
            item.get("retweets"),
            item.get("retweet_count"),
            deep_get(item, "legacy", "retweet_count"),
        )
    )
    replies = as_int(
        first_non_empty(
            item.get("replies"),
            item.get("reply_count"),
            deep_get(item, "legacy", "reply_count"),
        )
    )
    quotes = as_int(
        first_non_empty(
            item.get("quotes"),
            item.get("quote_count"),
            deep_get(item, "legacy", "quote_count"),
        )
    )

    url = first_non_empty(item.get("url"), item.get("tweet_url"))
    if not url and tweet_id and username:
        url = f"https://x.com/{username}/status/{tweet_id}"

    return {
        "id": tweet_id,
        "username": username,
        "text": text,
        "created_at": created_dt.isoformat(),
        "likes": likes,
        "retweets": retweets,
        "replies": replies,
        "quotes": quotes,
        "engagement": likes + (retweets * 2) + replies + (quotes * 2),
        "url": url or "",
    }


def fetch_user_tweets(
    username: str,
    base_url: str,
    token: str,
    timeout: int,
    max_results: int,
    include_replies: bool,
    include_retweets: bool,
    max_pages_per_user: int,
    request_delay_seconds: float,
    since: dt.datetime,
    until: dt.datetime,
) -> Tuple[str, List[Dict[str, Any]], Dict[str, int]]:
    endpoint = f"{base_url.rstrip('/')}/open/twitter_user_tweets"
    headers = {"Authorization": f"Bearer {token}"}
    payload: Dict[str, Any] = {
        "username": username,
        "product": "Latest",
        "maxResults": max_results,
        "includeReplies": include_replies,
        "includeRetweets": include_retweets,
    }

    raw_items: List[Dict[str, Any]] = []
    page_count = 0
    next_cursor: Optional[str] = None
    seen_cursors = set()
    base_delay = max(0.0, request_delay_seconds)
    if base_delay > 0:
        # Add a deterministic per-user stagger to avoid synchronized bursts.
        time.sleep(stable_stagger_seconds(username, min(base_delay, 0.6)))

    for _ in range(max(1, max_pages_per_user)):
        page_payload = dict(payload)
        if next_cursor:
            page_payload["cursor"] = next_cursor

        raw_response = post_json(
            url=endpoint,
            payload=page_payload,
            headers=headers,
            timeout=timeout,
            retries=4,
            backoff_seconds=2.0,
        )
        page_count += 1

        items = extract_tweet_items(raw_response)
        raw_items.extend(items)

        cursor_candidate = extract_next_cursor(raw_response)
        if not cursor_candidate or cursor_candidate in seen_cursors:
            break
        seen_cursors.add(cursor_candidate)
        next_cursor = cursor_candidate
        if base_delay > 0:
            time.sleep(base_delay)

    tweets: List[Dict[str, Any]] = []
    for item in raw_items:
        normalized = normalize_tweet(item, fallback_username=username)
        if not normalized:
            continue
        created_dt = parse_datetime(normalized["created_at"])
        if created_dt is None:
            continue
        if since <= created_dt <= until:
            tweets.append(normalized)

    tweets.sort(key=lambda x: x["created_at"], reverse=True)
    meta = {
        "pages": page_count,
        "fetched_rows": len(raw_items),
        "window_rows": len(tweets),
    }
    return username, tweets, meta


def fetch_users_once(
    usernames: List[str],
    args: argparse.Namespace,
    since: dt.datetime,
    until: dt.datetime,
    workers: int,
    request_delay_seconds: float,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, int]], Dict[str, str]]:
    tweets_by_user: Dict[str, List[Dict[str, Any]]] = {}
    fetch_meta: Dict[str, Dict[str, int]] = {}
    errors: Dict[str, str] = {}

    max_workers = max(1, workers)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                fetch_user_tweets,
                username,
                args.twitter_base_url,
                args.twitter_token,
                args.timeout,
                args.max_results,
                not args.disable_replies,
                not args.disable_retweets,
                args.max_pages_per_user,
                request_delay_seconds,
                since,
                until,
            ): username
            for username in usernames
        }

        for future in concurrent.futures.as_completed(futures):
            username = futures[future]
            try:
                user, tweets, meta = future.result()
                tweets_by_user[user] = tweets
                fetch_meta[user] = meta
            except Exception as exc:
                tweets_by_user[username] = []
                fetch_meta[username] = {"pages": 0, "fetched_rows": 0, "window_rows": 0}
                errors[username] = str(exc)

    return tweets_by_user, fetch_meta, errors


def collect_all_tweets(
    usernames: Iterable[str],
    args: argparse.Namespace,
    since: dt.datetime,
    until: dt.datetime,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, int]], Dict[str, str]]:
    tweets_by_user: Dict[str, List[Dict[str, Any]]] = {}
    fetch_meta: Dict[str, Dict[str, int]] = {}
    errors: Dict[str, str] = {}

    all_users = list(usernames)
    batch_size = max(1, args.batch_size)
    batches = list(chunked(all_users, batch_size))
    total_batches = len(batches)

    for idx, batch_users in enumerate(batches, start=1):
        print(
            f"[INFO] Fetch batch {idx}/{total_batches}: "
            f"{len(batch_users)} users (workers={max(1, args.workers)})"
        )
        batch_tweets, batch_meta, batch_errors = fetch_users_once(
            usernames=batch_users,
            args=args,
            since=since,
            until=until,
            workers=max(1, args.workers),
            request_delay_seconds=max(0.0, args.request_delay_seconds),
        )
        tweets_by_user.update(batch_tweets)
        fetch_meta.update(batch_meta)
        errors.update(batch_errors)

        if idx < total_batches and args.batch_sleep_seconds > 0:
            time.sleep(max(0.0, args.batch_sleep_seconds))

    pending_429 = [user for user, msg in errors.items() if is_rate_limit_error(msg)]
    for round_idx in range(1, max(0, args.rate_limit_retry_rounds) + 1):
        if not pending_429:
            break
        lowered_workers = max(1, args.workers // (2 ** round_idx))
        lowered_batch = max(1, args.batch_size // (2 ** round_idx))
        extra_wait = max(0.0, args.rate_limit_base_wait_seconds * round_idx)
        slower_delay = max(0.0, args.request_delay_seconds + (0.35 * round_idx))

        print(
            f"[WARN] Rate-limit recovery round {round_idx}: retrying {len(pending_429)} users "
            f"(workers={lowered_workers}, batch_size={lowered_batch}, "
            f"request_delay={slower_delay:.2f}s, wait={extra_wait:.1f}s)"
        )
        if extra_wait > 0:
            time.sleep(extra_wait)

        retry_batches = list(chunked(pending_429, lowered_batch))
        next_pending: List[str] = []
        for retry_idx, retry_users in enumerate(retry_batches, start=1):
            print(
                f"[INFO] Retry batch {retry_idx}/{len(retry_batches)}: "
                f"{len(retry_users)} users"
            )
            retry_tweets, retry_meta, retry_errors = fetch_users_once(
                usernames=retry_users,
                args=args,
                since=since,
                until=until,
                workers=lowered_workers,
                request_delay_seconds=slower_delay,
            )
            for user in retry_users:
                if user not in retry_errors:
                    tweets_by_user[user] = retry_tweets.get(user, [])
                    fetch_meta[user] = retry_meta.get(
                        user,
                        {"pages": 0, "fetched_rows": 0, "window_rows": 0},
                    )
                    errors.pop(user, None)
                else:
                    errors[user] = retry_errors[user]
                    if is_rate_limit_error(retry_errors[user]):
                        next_pending.append(user)

            if retry_idx < len(retry_batches) and args.batch_sleep_seconds > 0:
                time.sleep(max(0.0, args.batch_sleep_seconds))
        pending_429 = next_pending

    return tweets_by_user, fetch_meta, errors


def choose_tweets_for_llm(
    tweets_by_user: Dict[str, List[Dict[str, Any]]],
    max_per_user: int,
    max_total: int,
) -> List[Dict[str, Any]]:
    selected: List[Dict[str, Any]] = []

    for username in sorted(tweets_by_user.keys()):
        tweets = tweets_by_user[username]
        if not tweets:
            continue

        limit = max(1, max_per_user)
        recent_count = max(1, limit // 2)
        hot_count = max(1, limit - recent_count)

        recent = sorted(tweets, key=lambda x: x["created_at"], reverse=True)[:recent_count]
        hot = sorted(
            tweets,
            key=lambda x: (x.get("engagement", 0), x.get("created_at", "")),
            reverse=True,
        )[:hot_count]

        merged: List[Dict[str, Any]] = []
        seen = set()
        for tweet in recent + hot:
            key = tweet.get("id") or tweet.get("url") or f"{tweet.get('username')}::{tweet.get('text')}"
            if key in seen:
                continue
            seen.add(key)
            merged.append(tweet)
        selected.extend(merged[:limit])

    selected.sort(
        key=lambda x: (x.get("engagement", 0), x.get("created_at", "")),
        reverse=True,
    )
    return selected[: max(1, max_total)]


def format_user_label(username: str, user_profiles: Optional[Dict[str, Dict[str, str]]] = None) -> str:
    profile = (user_profiles or {}).get(username, {})
    name = profile.get("name", "").strip()
    if name:
        return f"@{username} ({name})"
    return f"@{username}"


def format_engagement_stats(tweet: Dict[str, Any], report_lang: str) -> str:
    labels = (
        (("likes", "赞"), ("retweets", "转推"), ("replies", "回复"), ("quotes", "引用"))
        if report_lang == "zh"
        else (("likes", "likes"), ("retweets", "retweets"), ("replies", "replies"), ("quotes", "quotes"))
    )
    parts: List[str] = []
    for key, label in labels:
        value = as_int(tweet.get(key, 0))
        if value > 0:
            if report_lang == "zh":
                parts.append(f"{label}{value}")
            else:
                parts.append(f"{label} {value}")
    return " ".join(parts)


def format_tweet_line(
    tweet: Dict[str, Any],
    max_text_len: int = 260,
    report_lang: str = "zh",
    user_profiles: Optional[Dict[str, Dict[str, str]]] = None,
) -> str:
    text = remove_urls(tweet.get("text", ""))
    if len(text) > max_text_len:
        text = text[: max_text_len - 3] + "..."

    user_label = format_user_label(tweet.get("username", ""), user_profiles)
    created_at = tweet.get("created_at", "")
    metrics = format_engagement_stats(tweet, report_lang)

    head_parts = [user_label, created_at]
    if metrics:
        head_parts.append(metrics)
    head = " | ".join(part for part in head_parts if part)

    if text:
        return f"- {head} | {text}"
    return f"- {head}"


def build_user_volume_lines(
    tweets_by_user: Dict[str, List[Dict[str, Any]]],
    top_n: int = 20,
    report_lang: str = "zh",
    user_profiles: Optional[Dict[str, Dict[str, str]]] = None,
) -> str:
    ranked = sorted(
        ((user, len(rows)) for user, rows in tweets_by_user.items()),
        key=lambda x: x[1],
        reverse=True,
    )
    if report_lang == "zh":
        lines = [
            f"- {format_user_label(user, user_profiles)}: {count} 条"
            for user, count in ranked[:top_n]
            if count > 0
        ]
        return "\n".join(lines) if lines else "- 本时间窗无推文"
    lines = [
        f"- {format_user_label(user, user_profiles)}: {count}"
        for user, count in ranked[:top_n]
        if count > 0
    ]
    return "\n".join(lines) if lines else "- no tweets in this window"


def build_llm_prompt(
    selected_tweets: List[Dict[str, Any]],
    tweets_by_user: Dict[str, List[Dict[str, Any]]],
    since: dt.datetime,
    until: dt.datetime,
    report_lang: str,
    user_profiles: Optional[Dict[str, Dict[str, str]]] = None,
) -> str:
    language_instruction = "Simplified Chinese" if report_lang == "zh" else "English"
    tweet_lines = "\n".join(
        format_tweet_line(
            tweet,
            report_lang=report_lang,
            user_profiles=user_profiles,
        )
        for tweet in selected_tweets
    )
    total_tweets = sum(len(rows) for rows in tweets_by_user.values())
    active_users = sum(1 for rows in tweets_by_user.values() if rows)
    user_volume = build_user_volume_lines(
        tweets_by_user=tweets_by_user,
        report_lang=report_lang,
        user_profiles=user_profiles,
    )

    return (
        f"Time window (UTC): {since.isoformat()} to {until.isoformat()}\n"
        f"Total monitored users: {len(tweets_by_user)}\n"
        f"Active users with tweets: {active_users}\n"
        f"Total tweets in window: {total_tweets}\n\n"
        f"Top users by volume:\n{user_volume}\n\n"
        "Tweets selected for analysis:\n"
        f"{tweet_lines}\n\n"
        "Write a daily intelligence brief in markdown.\n"
        f"Language: {language_instruction}\n"
        "Requirements:\n"
        "1) Base analysis only on the provided tweets.\n"
        "2) If evidence is weak, explicitly mark uncertainty.\n"
        "3) Keep output concise and scannable.\n"
        "4) Do not include raw URLs or markdown hyperlinks.\n"
        "5) Use these sections in order:\n"
        "   - Executive Summary\n"
        "   - Key Narratives\n"
        "   - High-Engagement Tweets\n"
        "   - Risks and Watchlist\n"
    )


def extract_chat_completion_text(response: Dict[str, Any]) -> str:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    message = choices[0].get("message", {})
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for chunk in content:
            if not isinstance(chunk, dict):
                continue
            text = chunk.get("text")
            if isinstance(text, str):
                parts.append(text)
        return "\n".join(parts).strip()
    return ""


def summarize_with_llm(
    prompt: str,
    api_key: str,
    model: str,
    base_url: str,
    timeout: int,
) -> str:
    if not api_key:
        return ""

    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a social intelligence analyst. "
                    "Use only provided evidence and do not hallucinate details."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    response = post_json(
        url=endpoint,
        payload=payload,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
        retries=1,
        backoff_seconds=1.5,
    )
    return extract_chat_completion_text(response)


def fallback_summary(
    tweets_by_user: Dict[str, List[Dict[str, Any]]],
    selected_tweets: List[Dict[str, Any]],
    report_lang: str,
    user_profiles: Optional[Dict[str, Dict[str, str]]] = None,
) -> str:
    total_tweets = sum(len(rows) for rows in tweets_by_user.values())
    active_users = sum(1 for rows in tweets_by_user.values() if rows)

    hot = sorted(
        selected_tweets,
        key=lambda x: (x.get("engagement", 0), x.get("created_at", "")),
        reverse=True,
    )[:10]
    hot_lines = "\n".join(
        format_tweet_line(
            tweet,
            max_text_len=180,
            report_lang=report_lang,
            user_profiles=user_profiles,
        )
        for tweet in hot
    )

    if report_lang == "zh":
        return (
            "## 执行摘要\n"
            f"- 活跃账号数: {active_users}\n"
            f"- 窗口内推文数: {total_tweets}\n"
            "- 未配置可用 LLM，已使用规则化摘要。\n\n"
            "## 高互动推文\n"
            f"{hot_lines or '- 无推文'}\n"
        )
    return (
        "## Executive Summary\n"
        f"- Active users: {active_users}\n"
        f"- Total tweets: {total_tweets}\n"
        "- LLM summary was unavailable; deterministic fallback generated.\n\n"
        "## High-Engagement Tweets\n"
        f"{hot_lines or '- no tweets'}\n"
    )


def build_report(
    summary_body: str,
    since: dt.datetime,
    until: dt.datetime,
    user_count: int,
    total_tweets: int,
    error_count: int,
    report_lang: str,
) -> str:
    if report_lang == "zh":
        title = f"每日 X 简报（{since.date()} 至 {until.date()}，UTC）"
        header = (
            f"# {title}\n\n"
            f"- 统计窗口（UTC）: {since.isoformat()} -> {until.isoformat()}\n"
            f"- 监控账号数: {user_count}\n"
            f"- 窗口内推文数: {total_tweets}\n"
            f"- 抓取失败账号数: {error_count}\n\n"
        )
    else:
        title = f"Daily X Brief ({since.date()} to {until.date()}, UTC)"
        header = (
            f"# {title}\n\n"
            f"- Window (UTC): {since.isoformat()} -> {until.isoformat()}\n"
            f"- Monitored users: {user_count}\n"
            f"- Tweets in window: {total_tweets}\n"
            f"- Fetch failures: {error_count}\n\n"
        )
    return header + summary_body.strip() + "\n"


def send_feishu_text(webhook_url: str, text: str, timeout: int) -> Dict[str, Any]:
    payload = {"msg_type": "text", "content": {"text": text}}
    return post_json(
        url=webhook_url,
        payload=payload,
        headers={},
        timeout=timeout,
        retries=1,
        backoff_seconds=1.0,
    )


def truncate_for_feishu(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    suffix = "\n\n[truncated for Feishu; see local markdown report for full content]"
    keep = max(0, max_chars - len(suffix))
    return text[:keep] + suffix


def write_outputs(
    output_dir: Path,
    tweets_by_user: Dict[str, List[Dict[str, Any]]],
    fetch_meta: Dict[str, Dict[str, int]],
    errors: Dict[str, str],
    report: str,
    since: dt.datetime,
    until: dt.datetime,
    generated_at: dt.datetime,
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = generated_at.strftime("%Y%m%d_%H%M%S")

    raw_path = output_dir / f"tweets_{stamp}.json"
    report_path = output_dir / f"daily_brief_{stamp}.md"

    raw_payload = {
        "generated_at": generated_at.isoformat(),
        "window_start_utc": since.isoformat(),
        "window_end_utc": until.isoformat(),
        "tweets_by_user": tweets_by_user,
        "fetch_meta": fetch_meta,
        "errors": errors,
    }

    raw_path.write_text(json.dumps(raw_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(report, encoding="utf-8")
    return raw_path, report_path


def main() -> int:
    args = parse_args()
    users_file = Path(args.users_file).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    try:
        usernames, user_profiles = load_user_profiles(users_file)
    except Exception as exc:
        print(f"[ERROR] Failed to load users file: {exc}", file=sys.stderr)
        return 1

    if not usernames:
        print("[ERROR] No usernames found in users file.", file=sys.stderr)
        return 1

    if args.expected_users > 0 and len(usernames) != args.expected_users:
        print(
            f"[WARN] Loaded {len(usernames)} users; expected {args.expected_users}. "
            "Continue anyway."
        )

    now_utc = dt.datetime.now(dt.timezone.utc)
    since_utc = now_utc - dt.timedelta(hours=max(1, args.hours))

    print(f"[INFO] Loaded {len(usernames)} usernames from {users_file}")
    print(f"[INFO] Collecting tweets in UTC window: {since_utc.isoformat()} -> {now_utc.isoformat()}")

    tweets_by_user, fetch_meta, fetch_errors = collect_all_tweets(
        usernames=usernames,
        args=args,
        since=since_utc,
        until=now_utc,
    )

    total_tweets = sum(len(rows) for rows in tweets_by_user.values())
    print(f"[INFO] Collected {total_tweets} tweets in the target window.")
    if fetch_errors:
        print(f"[WARN] {len(fetch_errors)} users failed during fetch.")

    selected_tweets = choose_tweets_for_llm(
        tweets_by_user=tweets_by_user,
        max_per_user=args.max_tweets_per_user_for_llm,
        max_total=args.max_total_tweets_for_llm,
    )
    print(f"[INFO] Selected {len(selected_tweets)} tweets for LLM summarization.")

    prompt = build_llm_prompt(
        selected_tweets=selected_tweets,
        tweets_by_user=tweets_by_user,
        since=since_utc,
        until=now_utc,
        report_lang=args.report_lang,
        user_profiles=user_profiles,
    )

    llm_summary = ""
    if args.openai_api_key:
        try:
            llm_summary = summarize_with_llm(
                prompt=prompt,
                api_key=args.openai_api_key,
                model=args.openai_model,
                base_url=args.openai_base_url,
                timeout=args.timeout,
            )
            if llm_summary:
                print(f"[INFO] LLM summary generated with model {args.openai_model}.")
        except Exception as exc:
            print(f"[WARN] LLM summary failed: {exc}")
    else:
        print("[WARN] OPENAI_API_KEY is not set; using fallback summary.")

    summary_body = llm_summary or fallback_summary(
        tweets_by_user=tweets_by_user,
        selected_tweets=selected_tweets,
        report_lang=args.report_lang,
        user_profiles=user_profiles,
    )
    summary_body = remove_unwanted_sections(summary_body, args.report_lang)
    summary_body = remove_links_from_markdown(summary_body)
    report = build_report(
        summary_body=summary_body,
        since=since_utc,
        until=now_utc,
        user_count=len(usernames),
        total_tweets=total_tweets,
        error_count=len(fetch_errors),
        report_lang=args.report_lang,
    )

    raw_path, report_path = write_outputs(
        output_dir=output_dir,
        tweets_by_user=tweets_by_user,
        fetch_meta=fetch_meta,
        errors=fetch_errors,
        report=report,
        since=since_utc,
        until=now_utc,
        generated_at=now_utc,
    )
    print(f"[INFO] Wrote raw tweet data: {raw_path}")
    print(f"[INFO] Wrote markdown report: {report_path}")

    if args.dry_run:
        print("[INFO] Dry run enabled; skipped Feishu delivery.")
        return 0

    message = truncate_for_feishu(report, max_chars=max(500, args.feishu_max_chars))
    try:
        feishu_resp = send_feishu_text(args.feishu_webhook, message, timeout=args.timeout)
        status = feishu_resp.get("StatusCode")
        if status not in (0, "0", None):
            print(f"[WARN] Feishu response indicates failure: {feishu_resp}")
        else:
            print("[INFO] Feishu delivery completed.")
    except Exception as exc:
        print(f"[ERROR] Failed to send Feishu message: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
