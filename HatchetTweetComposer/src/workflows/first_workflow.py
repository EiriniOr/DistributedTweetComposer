from __future__ import annotations

import json
import re
from typing import List

from pydantic import BaseModel, field_validator
from hatchet_sdk import Context
from hatchet_client import hatchet
from openai import OpenAI

openai = OpenAI()  # needs OPENAI_API_KEY in env

MAX_TWEET_LEN = 280
HASHTAG_RE = re.compile(r"#(?!\d)\w{1,50}")  # simple, avoids pure-digit tags


class ComposeTweetInput(BaseModel):
    prompt: str


class ComposeTweetResponse(BaseModel):
    tweet: str
    hashtags: List[str]

    @field_validator("tweet")
    @classmethod
    def _trim_tweet(cls, v: str) -> str:
        v = v.strip()
        return v[:MAX_TWEET_LEN]

    @field_validator("hashtags")
    @classmethod
    def _clean_hashtags(cls, tags: List[str]) -> List[str]:
        cleaned = []
        for t in tags:
            t = t.strip()
            if not t:
                continue
            if not t.startswith("#"):
                t = "#" + t
            m = HASHTAG_RE.fullmatch(t)
            if m:
                cleaned.append("#" + m.group(0).lstrip("#"))
        # dedupe, preserve order, cap to 5
        seen = set()
        uniq = []
        for t in cleaned:
            if t.lower() not in seen:
                seen.add(t.lower())
                uniq.append(t)
        return uniq[:5]


def _prompt_for_json(prompt: str) -> list[dict]:
    """Chat messages to force JSON result."""
    sys = (
        "You are a concise social-media copywriter. "
        "Return a JSON object with keys 'tweet' (<= 240 chars, no trailing spaces) "
        "and 'hashtags' (array of 2–5 short topic tags without commentary). "
        "Do not include code fences or extra text."
    )
    usr = (
        f"Write a single engaging tweet about: {prompt}\n"
        "- Audience: general\n"
        "- Tone: friendly, informative\n"
        "- No emojis. Avoid URLs.\n"
        "- Hashtags: do NOT include inside the tweet; return them only in the JSON array."
    )
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": usr},
    ]


@hatchet.task(name="twitter.compose-tweet", input_validator=ComposeTweetInput)
async def compose_tweet(input: ComposeTweetInput, ctx: Context) -> ComposeTweetResponse:
    # Hatchet Python: use ctx.log(...) (function), not ctx.log.info/.warning
    ctx.log({"message": "Composing tweet", "prompt": input.prompt})

    completion = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=_prompt_for_json(input.prompt),
        temperature=0.7,
        response_format={"type": "json_object"},
        max_tokens=300,
    )

    raw = completion.choices[0].message.content
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError:
        ctx.log({"level": "warning", "message": "Model returned non-JSON. Falling back."})
        data = {"tweet": "Here’s a quick take.", "hashtags": ["#AI"]}

    tweet = str(data.get("tweet", "")).strip()
    # strip hashtags that slipped into the tweet body
    tweet_wo_tags = re.sub(HASHTAG_RE, "", tweet).strip()[:MAX_TWEET_LEN]

    hashtags = data.get("hashtags") or []
    if not isinstance(hashtags, list):
        hashtags = [str(hashtags)]

    resp = ComposeTweetResponse(tweet=tweet_wo_tags, hashtags=[str(h) for h in hashtags])

    ctx.log({"message": "Composed tweet", "tweet_len": len(resp.tweet), "hashtags": resp.hashtags})
    return resp
