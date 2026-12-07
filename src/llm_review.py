import json
import os
import time

from dotenv import load_dotenv
from groq import Groq, RateLimitError

load_dotenv()
client = Groq(api_key=os.environ["GROQ_API_KEY"])

MODEL = "openai/gpt-oss-120b"
MAX_CHARS = 1000  # long comments are cut to keep token use (and cost) down

SYSTEM_PROMPT = """You are a content moderation assistant for an online community.
Decide if the comment should be flagged as toxic.

Flag as toxic: insults, personal attacks, harassment, threats of violence,
obscene abuse, and attacks on people for their identity (race, religion,
gender, sexuality, disability, nationality).

Do NOT flag: polite disagreement, harsh but fair criticism, sarcasm without
abuse, someone quoting or reporting abuse, or respectful discussion that
merely mentions an identity group.

Reply with JSON only, in exactly this shape:
{"toxic": true or false,
 "category": "none" | "insult" | "obscene" | "threat" | "identity_attack" | "other",
 "confidence": a number from 0 to 1,
 "reason": "at most 12 words"}"""


def review_comment(text, retries=3):
    """Ask the LLM about one comment. Returns a dict with the verdict,
    token counts and latency (we need those for the cost comparison)."""
    text = text[:MAX_CHARS]
    for attempt in range(retries):
        try:
            start = time.time()
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": "Comment:\n" + text},
                ],
                temperature=0,
                max_completion_tokens=400,
                reasoning_effort="low",
                response_format={"type": "json_object"},
            )
            latency = time.time() - start
            result = json.loads(resp.choices[0].message.content)
            return {
                "toxic": bool(result.get("toxic")),
                "category": result.get("category", "other"),
                "confidence": float(result.get("confidence", 0.5)),
                "reason": result.get("reason", ""),
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "latency_s": latency,
                "error": None,
            }
        except RateLimitError:
            time.sleep(10 * (attempt + 1))  # wait and try again
        except Exception as e:
            return {"toxic": None, "category": None, "confidence": None,
                    "reason": "", "prompt_tokens": 0, "completion_tokens": 0,
                    "latency_s": 0.0, "error": str(e)}
    return {"toxic": None, "category": None, "confidence": None, "reason": "",
            "prompt_tokens": 0, "completion_tokens": 0, "latency_s": 0.0,
            "error": "rate limited"}