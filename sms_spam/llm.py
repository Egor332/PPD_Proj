"""Zero-shot and few-shot SMS spam classification with a chat-completion LLM API.

OpenAI and Gemini are reached through the OpenAI-compatible Chat Completions API.
API keys are read from environment variables (or a local, git-ignored `.env`).
"""

import argparse
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from sms_spam.data import PROJECT_ROOT, load_splits
from sms_spam.evaluation import evaluate_predictions

DEFAULT_LLM_CONFIG_PATH = PROJECT_ROOT / "configs" / "llm.json"
LLM_RESULTS_DIR = PROJECT_ROOT / "reports" / "milestone4" / "llm"
LABELS = ("ham", "spam")
MODES = ("zero_shot", "few_shot")

PROVIDERS = {
    "openai": {"base_url": None, "api_key_env": "OPENAI_API_KEY"},
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key_env": "GEMINI_API_KEY",
    },
}

PROMPTS = {
    "v1_minimal": {
        "system": (
            "You classify SMS messages. Reply with exactly one lowercase word: "
            "spam or ham."
        ),
        "user": "SMS: {text}\nLabel:",
    },
    "v2_definition": {
        "system": (
            "You classify SMS messages as spam or ham.\n"
            "spam: unsolicited commercial or fraudulent messages, for example prize or "
            "lottery claims, premium-rate numbers, adverts, subscription offers, or requests "
            "to call or text a number to claim something.\n"
            "ham: ordinary messages between people, including informal language, slang, "
            "abbreviations and typos.\n"
            "Reply with exactly one lowercase word: spam or ham."
        ),
        "user": 'Message:\n"""{text}"""\nAnswer:',
    },
    "v3_base_rate": {
        "system": (
            "You classify SMS messages as spam or ham. Most messages (about 87%) are "
            "ham: personal, informal messages between people. Label a message spam only "
            "if it is unsolicited marketing, a prize or lottery claim, a premium-rate or "
            "subscription offer, or another attempt to make the recipient call, text, "
            "reply or pay.\n"
            "Reply with exactly one lowercase word: spam or ham."
        ),
        "user": 'Message:\n"""{text}"""\nAnswer:',
    },
}

PARSING_RULES = (
    "Lowercase the response and replace every non-letter run with one space. "
    "The label is the first word if it is 'spam' or 'ham'; a leading 'label', 'answer', "
    "'classification' or 'category' word is skipped first. Any other response (empty, "
    "refusal, explanation without a leading label, API failure after retries) is invalid. "
    "Invalid responses stay in the evaluation and are scored as the wrong class."
)
BATCH_PARSING_RULES = (
    "Several messages share one request. Each response line is a record id and one "
    "label, spam or ham. Lines are matched by id. If the response has no ids and exactly "
    "one label per message, lines are matched in order. A message with no label is "
    "invalid and is scored as the wrong class. Unparsed messages from a longer batch are "
    "sent again in a smaller batch."
)
_SINGLE_REPLY = "Reply with exactly one lowercase word: spam or ham."
_BATCH_REPLY = (
    "You are given several SMS messages, one per line, each starting with its id. "
    "Reply with exactly one line per message, in the same order. "
    "Each line is the message id, a single space, and one lowercase word: spam or ham. "
    "Do not add any other text."
)
_TOKENS_PER_MESSAGE = 16
_PREFIX_WORDS = {"label", "answer", "classification", "category"}


@dataclass(frozen=True)
class FewShotConfig:
    examples_per_class: int = 4
    max_characters: int = 200
    seed: int = 42


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float | None = 0.0
    max_tokens: int | None = 5
    max_tokens_parameter: str = "max_tokens"
    seed: int | None = 42
    request_timeout_seconds: float = 60
    max_retries: int = 6
    max_workers: int = 4
    requests_per_minute: float | None = None
    price_per_million_input_tokens: float = 0.0
    price_per_million_output_tokens: float = 0.0
    few_shot: FewShotConfig = field(default_factory=FewShotConfig)
    prompt_candidates: tuple[str, ...] = tuple(PROMPTS)
    validation_sample_size: int | None = None
    test_runs: int = 3
    batch_size: int = 1

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise ValueError(f"Unknown provider {self.provider!r}; choose one of {list(PROVIDERS)}.")
        if self.max_tokens_parameter not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("max_tokens_parameter must be max_tokens or max_completion_tokens.")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError("batch_size must be an integer of at least 1.")
        unknown = set(self.prompt_candidates) - set(PROMPTS)
        if unknown:
            raise ValueError(f"Unknown prompts {sorted(unknown)}.")

    def request_parameters(self) -> dict[str, object]:
        """Parameters sent with every request; None values are omitted."""
        parameters = {
            "temperature": self.temperature,
            self.max_tokens_parameter: self.max_tokens,
            "seed": self.seed,
        }
        return {key: value for key, value in parameters.items() if value is not None}


def load_llm_config(path: str | Path = DEFAULT_LLM_CONFIG_PATH) -> LLMConfig:
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    few_shot = FewShotConfig(**settings.pop("few_shot", {}))
    if "prompt_candidates" in settings:
        settings["prompt_candidates"] = tuple(settings["prompt_candidates"])
    return LLMConfig(few_shot=few_shot, **settings)


def load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(PROJECT_ROOT / ".env")


def make_client(config: LLMConfig):
    """OpenAI SDK client for the configured provider; fails early without a key."""
    from openai import OpenAI

    load_dotenv_if_available()
    provider = PROVIDERS[config.provider]
    api_key = os.environ.get(provider["api_key_env"])
    if not api_key:
        raise RuntimeError(
            f"Set {provider['api_key_env']} in the environment or in a local .env file."
        )
    return OpenAI(
        api_key=api_key, base_url=provider["base_url"],
        timeout=config.request_timeout_seconds, max_retries=0,
    )


def api_key_available(config: LLMConfig) -> bool:
    load_dotenv_if_available()
    return bool(os.environ.get(PROVIDERS[config.provider]["api_key_env"]))


def stratified_sample(records: pd.DataFrame, size: int | None, *, seed: int = 42) -> pd.DataFrame:
    """Fixed class-proportional sample, chosen before any LLM call."""
    if size is None or size >= len(records):
        return records.reset_index(drop=True)
    fraction = size / len(records)
    parts = [
        group.sample(n=max(1, round(len(group) * fraction)), random_state=seed)
        for _, group in records.groupby("label")
    ]
    return pd.concat(parts).sort_values("record_id").reset_index(drop=True)


def select_few_shot_examples(train: pd.DataFrame, config: FewShotConfig) -> pd.DataFrame:
    """Balanced random examples drawn only from training records, in a fixed shuffled order."""
    eligible = train[train["text"].str.len() <= config.max_characters]
    parts = []
    for label in LABELS:
        pool = eligible[eligible["label"] == label]
        if len(pool) < config.examples_per_class:
            raise ValueError(f"Not enough short {label} training messages for few-shot.")
        parts.append(pool.sample(n=config.examples_per_class, random_state=config.seed))
    return pd.concat(parts).sample(frac=1, random_state=config.seed).reset_index(drop=True)


def build_messages(
    prompt_id: str, text: str, examples: pd.DataFrame | None = None,
) -> list[dict[str, str]]:
    prompt = PROMPTS[prompt_id]
    messages = [{"role": "system", "content": prompt["system"]}]
    if examples is not None:
        for example in examples.itertuples(index=False):
            messages.append({"role": "user", "content": prompt["user"].format(text=example.text)})
            messages.append({"role": "assistant", "content": example.label})
    messages.append({"role": "user", "content": prompt["user"].format(text=text)})
    return messages


def batch_system(prompt_id: str) -> str:
    """Same classification instructions, with one id-and-label line per message."""
    system = PROMPTS[prompt_id]["system"]
    if _SINGLE_REPLY not in system:
        raise ValueError(f"Prompt {prompt_id} has no single-label reply instruction to replace.")
    return system.replace(_SINGLE_REPLY, _BATCH_REPLY)


def format_batch_query(records: pd.DataFrame) -> str:
    lines = [f"{row.record_id} {' '.join(row.text.split())}" for row in records.itertuples(index=False)]
    return "Messages:\n" + "\n".join(lines) + "\nLabels:"


def build_batch_messages(
    prompt_id: str, records: pd.DataFrame, examples: pd.DataFrame | None = None,
) -> list[dict[str, str]]:
    """One request for many messages. Few-shot is a single demonstration batch."""
    messages = [{"role": "system", "content": batch_system(prompt_id)}]
    if examples is not None and len(examples):
        messages.append({"role": "user", "content": format_batch_query(examples)})
        messages.append({
            "role": "assistant",
            "content": "\n".join(f"{row.record_id} {row.label}" for row in examples.itertuples(index=False)),
        })
    messages.append({"role": "user", "content": format_batch_query(records)})
    return messages


def parse_batch_labels(response: str | None, record_ids: list[str]) -> dict[str, str | None]:
    """Match labels by record id, or by order when every line is a bare label."""
    assigned = {record_id: None for record_id in record_ids}
    if not response:
        return assigned
    text = response.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    expected = set(record_ids)
    id_labels: dict[str, str] = {}
    bare: list[str] = []
    saw_id = False
    for line in text.splitlines():
        lowered = line.lower()
        ids = [found for found in re.findall(r"sms_\d+", lowered) if found in expected]
        words = re.sub(r"[^a-z]+", " ", lowered).split()
        labels = [word for word in words if word in LABELS]
        if ids and labels:
            saw_id = True
            id_labels.setdefault(ids[0], labels[0])
        elif not ids and len(labels) == 1 and len(words) <= 4:
            bare.append(labels[0])
    if saw_id:
        for record_id in record_ids:
            assigned[record_id] = id_labels.get(record_id)
        return assigned
    if len(bare) == len(record_ids):
        for record_id, label in zip(record_ids, bare):
            assigned[record_id] = label
    return assigned


def parse_label(response: str | None) -> str | None:
    """Return 'spam', 'ham' or None for an invalid response (see PARSING_RULES)."""
    if not response:
        return None
    words = re.sub(r"[^a-z]+", " ", response.lower()).split()
    if words and words[0] in _PREFIX_WORDS:
        words = words[1:]
    if words and words[0] in LABELS:
        return words[0]
    return None


def predictions_from_labels(records: pd.DataFrame, parsed: pd.Series) -> pd.DataFrame:
    """Score invalid answers as the wrong class so they are never dropped from evaluation."""
    y_true = records["label"].to_numpy()
    parsed = parsed.reindex(records["record_id"]).to_numpy()
    valid = pd.notna(parsed)
    wrong = pd.Series(y_true).map({"spam": "ham", "ham": "spam"}).to_numpy()
    y_pred = [p if ok else w for p, ok, w in zip(parsed, valid, wrong)]
    return pd.DataFrame({
        "record_id": records["record_id"].to_numpy(),
        "y_true": y_true,
        "y_pred": y_pred,
        "p_spam": [1.0 if label == "spam" else 0.0 for label in y_pred],
        "parsed_label": [p if ok else "invalid" for p, ok in zip(parsed, valid)],
    })


class _RateLimiter:
    def __init__(self, requests_per_minute: float | None) -> None:
        self.interval = 60.0 / requests_per_minute if requests_per_minute else 0.0
        self.lock = threading.Lock()
        self.next_time = 0.0

    def wait(self) -> None:
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next_time - now)
            self.next_time = max(now, self.next_time) + self.interval
        if delay:
            time.sleep(delay)


def _is_retryable(error: Exception) -> bool:
    try:
        import openai
    except ImportError:
        return False
    return isinstance(error, (
        openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError,
        openai.InternalServerError,
    ))


def call_llm(client, config: LLMConfig, messages, limiter: _RateLimiter) -> dict[str, object]:
    """One request with exponential backoff; returns the raw response and its metadata."""
    error = None
    for attempt in range(1, config.max_retries + 2):
        limiter.wait()
        start = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=config.model, messages=messages, **config.request_parameters(),
            )
        except Exception as caught:
            error = caught
            if not _is_retryable(caught) or attempt > config.max_retries:
                break
            time.sleep(min(60.0, 2.0 ** attempt))
            continue
        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        return {
            "raw_response": choice.message.content,
            "finish_reason": choice.finish_reason,
            "response_model": getattr(response, "model", None),
            "system_fingerprint": getattr(response, "system_fingerprint", None),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "latency_seconds": time.perf_counter() - start,
            "attempts": attempt,
            "error": None,
        }
    return {
        "raw_response": None, "finish_reason": None, "response_model": None,
        "system_fingerprint": None, "prompt_tokens": None, "completion_tokens": None,
        "latency_seconds": None, "attempts": attempt,
        "error": f"{type(error).__name__}: {error}",
    }


@dataclass(frozen=True)
class LLMRunResult:
    name: str
    run_dir: Path
    responses: pd.DataFrame
    predictions: pd.DataFrame
    metrics: dict[str, object]

    def summary(self) -> dict[str, object]:
        return {
            "run": self.name,
            **{k: v for k, v in self.metrics.items() if isinstance(v, (int, float))},
        }


def run_name(prompt_id: str, mode: str, run_index: int) -> str:
    return f"{prompt_id}__{mode}__run{run_index}"


def _run_config(
    config: LLMConfig, *, split: str, prompt_id: str, mode: str, run_index: int,
    records: pd.DataFrame, examples: pd.DataFrame | None,
) -> dict[str, object]:
    settings = asdict(config)
    return {
        "provider": config.provider,
        "base_url": PROVIDERS[config.provider]["base_url"],
        "model": config.model,
        "request_parameters": config.request_parameters(),
        "split": split,
        "records": len(records),
        "record_ids_sha256": hashlib.sha256(
            "\n".join(records["record_id"]).encode("utf-8")
        ).hexdigest(),
        "mode": mode,
        "prompt_id": prompt_id,
        "system_prompt": batch_system(prompt_id) if config.batch_size > 1 else PROMPTS[prompt_id]["system"],
        "user_template": (
            "Messages:\\n{id} {text}\\n...\\nLabels:"
            if config.batch_size > 1 else PROMPTS[prompt_id]["user"]
        ),
        "batch_size": config.batch_size,
        "max_tokens_per_message": _TOKENS_PER_MESSAGE if config.batch_size > 1 else None,
        "few_shot_examples": (
            examples[["record_id", "label", "text"]].to_dict(orient="records")
            if examples is not None else []
        ),
        "few_shot_selection": settings["few_shot"] if examples is not None else None,
        "few_shot_format": (
            "one demonstration batch of the selected examples, then the query batch"
            if config.batch_size > 1 and examples is not None
            else "alternating user/assistant turns before the query"
        ),
        "parsing_rules": BATCH_PARSING_RULES if config.batch_size > 1 else PARSING_RULES,
        "run_index": run_index,
        "invalid_response_rule": "scored as the opposite of the reference label",
        "prices_per_million_tokens": {
            "input": config.price_per_million_input_tokens,
            "output": config.price_per_million_output_tokens,
        },
    }


def _load_responses(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    frame = pd.DataFrame(lines)
    # Later lines (retries of earlier failures) take precedence.
    return frame.drop_duplicates("record_id", keep="last").reset_index(drop=True)


def _response_entry(
    record_id: str, result: dict[str, object], raw_response: str | None, *,
    split: str, mode: str, prompt_id: str, run_index: int, requested_model: str,
    bill: bool, batch_size_sent: int,
) -> dict[str, object]:
    return {
        "record_id": record_id, "split": split, "mode": mode, "prompt_id": prompt_id,
        "run_index": run_index, "requested_model": requested_model,
        "requested_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_response": raw_response,
        "finish_reason": result["finish_reason"],
        "response_model": result["response_model"],
        "system_fingerprint": result["system_fingerprint"],
        "prompt_tokens": result["prompt_tokens"] if bill else 0,
        "completion_tokens": result["completion_tokens"] if bill else 0,
        "latency_seconds": result["latency_seconds"],
        "attempts": result["attempts"],
        "error": result["error"],
        "parsed_label": parse_label(raw_response),
        "batch_size_sent": batch_size_sent,
    }


def _classify_batch(
    chunk_ids: list[str], frame: pd.DataFrame, *, client, config: LLMConfig,
    limiter: _RateLimiter, prompt_id: str, examples: pd.DataFrame | None,
    split: str, mode: str, run_index: int,
) -> list[dict[str, object]]:
    """One request for the chunk. Messages without a label are sent again in smaller chunks."""
    rows = frame.loc[list(chunk_ids)].reset_index()
    messages = build_batch_messages(prompt_id, rows, examples)
    call_config = replace(config, max_tokens=max(32, _TOKENS_PER_MESSAGE * len(chunk_ids)))
    result = call_llm(client, call_config, messages, limiter)
    shared = dict(
        split=split, mode=mode, prompt_id=prompt_id, run_index=run_index,
        requested_model=config.model, batch_size_sent=len(chunk_ids),
    )
    if result["error"]:
        return [
            _response_entry(record_id, result, None, bill=index == 0, **shared)
            for index, record_id in enumerate(chunk_ids)
        ]

    labels = parse_batch_labels(result["raw_response"], list(chunk_ids))
    found = [record_id for record_id in chunk_ids if labels[record_id]]
    missing = [record_id for record_id in chunk_ids if not labels[record_id]]
    entries = [
        _response_entry(record_id, result, labels[record_id], bill=index == 0, **shared)
        for index, record_id in enumerate(found)
    ]
    if not missing:
        return entries
    if len(chunk_ids) == 1:
        return [_response_entry(chunk_ids[0], result, result["raw_response"], bill=True, **shared)]
    if not found:
        midpoint = len(chunk_ids) // 2
        left = _classify_batch(
            chunk_ids[:midpoint], frame, client=client, config=config, limiter=limiter,
            prompt_id=prompt_id, examples=examples, split=split, mode=mode, run_index=run_index,
        )
        right = _classify_batch(
            chunk_ids[midpoint:], frame, client=client, config=config, limiter=limiter,
            prompt_id=prompt_id, examples=examples, split=split, mode=mode, run_index=run_index,
        )
        if left:
            left[0]["prompt_tokens"] = (left[0]["prompt_tokens"] or 0) + (result["prompt_tokens"] or 0)
            left[0]["completion_tokens"] = (left[0]["completion_tokens"] or 0) + (result["completion_tokens"] or 0)
        return left + right
    entries.extend(_classify_batch(
        missing, frame, client=client, config=config, limiter=limiter,
        prompt_id=prompt_id, examples=examples, split=split, mode=mode, run_index=run_index,
    ))
    return entries


def run_llm_classification(
    records: pd.DataFrame,
    *,
    split: str,
    prompt_id: str,
    mode: str,
    run_index: int = 0,
    config: LLMConfig,
    train: pd.DataFrame | None = None,
    client=None,
    output_dir: str | Path = LLM_RESULTS_DIR,
    progress: bool = True,
) -> LLMRunResult:
    """Classify all records, appending raw responses to a JSONL log that supports resuming.

    Records already answered without an API error are not requested again.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}.")
    examples = None
    if mode == "few_shot":
        if train is None:
            raise ValueError("Few-shot prompting needs the training records.")
        examples = select_few_shot_examples(train, config.few_shot)
        leaked = set(examples["record_id"]) & set(records["record_id"])
        if leaked:
            raise ValueError(f"Few-shot examples overlap the evaluated records: {sorted(leaked)}")

    name = run_name(prompt_id, mode, run_index)
    run_dir = Path(output_dir) / split / name
    run_dir.mkdir(parents=True, exist_ok=True)
    run_config = _run_config(
        config, split=split, prompt_id=prompt_id, mode=mode, run_index=run_index,
        records=records, examples=examples,
    )
    config_path = run_dir / "config.json"
    if config_path.is_file():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        previous.pop("started_at_utc", None)
        if previous != json.loads(json.dumps(run_config)):
            raise ValueError(
                f"{run_dir} was created with a different configuration; use another output_dir."
            )
        run_config["started_at_utc"] = json.loads(config_path.read_text(encoding="utf-8")).get(
            "started_at_utc"
        )
    else:
        run_config["started_at_utc"] = datetime.now(timezone.utc).isoformat()
    config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")

    log_path = run_dir / "responses.jsonl"
    done = _load_responses(log_path)
    finished = set(done.loc[done["error"].isna(), "record_id"]) if not done.empty else set()
    pending = records[~records["record_id"].isin(finished)]

    if len(pending):
        client = make_client(config) if client is None else client
        limiter = _RateLimiter(config.requests_per_minute)
        write_lock = threading.Lock()
        texts = dict(zip(pending["record_id"], pending["text"]))

        def work(record_id: str) -> list[dict[str, object]]:
            messages = build_messages(prompt_id, texts[record_id], examples)
            result = call_llm(client, config, messages, limiter)
            return [{
                "record_id": record_id, "split": split, "mode": mode, "prompt_id": prompt_id,
                "run_index": run_index, "requested_model": config.model,
                "requested_at_utc": datetime.now(timezone.utc).isoformat(),
                **result, "parsed_label": parse_label(result["raw_response"]),
            }]

        if config.batch_size == 1:
            jobs = [[record_id] for record_id in texts]
        else:
            ordered = pending["record_id"].tolist()
            jobs = [ordered[start:start + config.batch_size] for start in range(0, len(ordered), config.batch_size)]
            indexed = pending.set_index("record_id")

            def work_batch(chunk_ids: list[str]) -> list[dict[str, object]]:
                return _classify_batch(
                    chunk_ids, indexed, client=client, config=config, limiter=limiter,
                    prompt_id=prompt_id, examples=examples, split=split, mode=mode,
                    run_index=run_index,
                )

        worker = work if config.batch_size == 1 else work_batch
        with log_path.open("a", encoding="utf-8") as log, ThreadPoolExecutor(
            max_workers=max(1, config.max_workers)
        ) as pool:
            futures = [pool.submit(worker, job if config.batch_size > 1 else job[0]) for job in jobs]
            finished_records = 0
            for count, future in enumerate(as_completed(futures), start=1):
                entries = future.result()
                with write_lock:
                    for entry in entries:
                        log.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    log.flush()
                finished_records += len(entries)
                if progress and (count == len(futures) or finished_records % 100 < len(entries)):
                    print(f"[{name}] {finished_records}/{len(pending)} records done", flush=True)

    responses = _load_responses(log_path)
    responses = responses[responses["record_id"].isin(records["record_id"])]
    parsed = responses.set_index("record_id")["raw_response"].map(parse_label)
    predictions = predictions_from_labels(records, parsed)
    metrics = evaluate_predictions(predictions)
    usage = responses[["prompt_tokens", "completion_tokens"]].fillna(0).sum()
    # In batch mode every message of a request carries that request's latency and only the
    # first one carries its tokens.
    batch_sizes = responses.get("batch_size_sent", pd.Series(1, index=responses.index)).fillna(1)
    metrics.update({
        "invalid_responses": int((predictions["parsed_label"] == "invalid").sum()),
        "invalid_rate": float((predictions["parsed_label"] == "invalid").mean()),
        "api_errors": int(responses["error"].notna().sum()),
        "prompt_tokens": int(usage["prompt_tokens"]),
        "completion_tokens": int(usage["completion_tokens"]),
        "estimated_cost_usd": float(
            usage["prompt_tokens"] * config.price_per_million_input_tokens / 1e6
            + usage["completion_tokens"] * config.price_per_million_output_tokens / 1e6
        ),
        "mean_latency_seconds": float(responses["latency_seconds"].mean()),
        "latency_seconds_per_message": float((responses["latency_seconds"] / batch_sizes).mean()),
        "api_requests": int((responses["prompt_tokens"].fillna(0) > 0).sum()),
        "response_models": sorted(set(responses["response_model"].dropna())),
        "system_fingerprints": sorted(set(responses["system_fingerprint"].dropna())),
    })
    predictions.to_csv(run_dir / "predictions.csv", index=False, lineterminator="\n")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return LLMRunResult(name, run_dir, responses, predictions, metrics)


def memorization_probe(
    records: pd.DataFrame, *, config: LLMConfig, client=None,
    output_path: str | Path = LLM_RESULTS_DIR / "memorization_probe.jsonl",
) -> pd.DataFrame:
    """Ask the model to continue the first half of messages and compare with the true rest.

    High similarity suggests the public corpus was seen in pre-training; low similarity
    does not prove the opposite.
    """
    client = make_client(config) if client is None else client
    limiter = _RateLimiter(config.requests_per_minute)
    probe_config = replace(config, max_tokens=80, max_workers=1)
    rows = []
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as log:
        for record in records.itertuples(index=False):
            words = record.text.split()
            cut = max(1, len(words) // 2)
            prefix, suffix = " ".join(words[:cut]), " ".join(words[cut:])
            messages = [
                {"role": "system", "content": (
                    "You continue SMS messages from the public SMS Spam Collection dataset. "
                    "Output only the exact remaining text of the message."
                )},
                {"role": "user", "content": f"Message start: {prefix}"},
            ]
            result = call_llm(client, probe_config, messages, limiter)
            completion = result["raw_response"] or ""
            row = {
                "record_id": record.record_id, "label": record.label, "prefix": prefix,
                "true_suffix": suffix, "completion": completion,
                "similarity": SequenceMatcher(None, suffix.lower(), completion.lower()).ratio(),
                "response_model": result["response_model"], "error": result["error"],
            }
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--prompts", nargs="+", choices=list(PROMPTS))
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--config", type=Path, default=DEFAULT_LLM_CONFIG_PATH)
    parser.add_argument("--output-dir", type=Path, default=LLM_RESULTS_DIR)
    arguments = parser.parse_args()

    config = load_llm_config(arguments.config)
    splits = load_splits("no_duplicates", include_test=arguments.split == "test")
    records = splits.test if arguments.split == "test" else stratified_sample(
        splits.validation, config.validation_sample_size, seed=42,
    )
    results = [
        run_llm_classification(
            records, split=arguments.split, prompt_id=prompt_id, mode=mode,
            run_index=run_index, config=config, train=splits.train,
            output_dir=arguments.output_dir,
        )
        for prompt_id in (arguments.prompts or config.prompt_candidates)
        for mode in arguments.modes
        for run_index in range(arguments.runs)
    ]
    summary = pd.DataFrame([result.summary() for result in results])
    print(summary[[
        "run", "f1_spam", "precision_spam", "recall_spam", "invalid_responses", "api_errors",
        "estimated_cost_usd",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
