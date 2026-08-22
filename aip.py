#!/usr/bin/env python3
"""
aip - AI Parallel Executor

Logical rewrite of sshp (https://github.com/bahamas10/sshp) for AI inference.

Same shape:
  - list of targets (prompts) + one command/template
  - concurrent execution with hard max-jobs limit
  - three output modes: line, group, join
  - streaming or full-buffer coalescing
  - aggregate exit status

Usage:
  aip [-m maxjobs] [-f file] [--mode line|group|join] prompt ...
  echo -e "prompt one\\nprompt two" | aip -m 4 "Summarize: {prompt}"

Requires: pip install openai  (or set AIP_BACKEND=mock for dry testing)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

# ---------------------------------------------------------------------------
# Types (mirror Host / ChildProcess / FdEvent)
# ---------------------------------------------------------------------------

class State(Enum):
    READY = auto()
    RUNNING = auto()
    DONE = auto()


class Mode(Enum):
    LINE = "line"
    GROUP = "group"
    JOIN = "join"


@dataclass
class Target:
    id: str
    prompt: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Child:
    target: Target
    state: State = State.READY
    task: Optional[asyncio.Task] = None
    output: str = ""
    tokens: List[str] = field(default_factory=list)
    exit_code: int = -1
    started: float = 0.0
    finished: float = 0.0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Global runtime state (for SIGUSR1 status)
# ---------------------------------------------------------------------------

_running: Dict[str, Child] = {}
_done: List[Child] = []
_queue_size: int = 0
_start_time: float = 0.0
_opts: Any = None


def _status_handler(signum, frame):
    """SIGUSR1 / SIGINFO analogue of sshp status dump."""
    now = time.monotonic()
    elapsed = now - _start_time
    print(f"\n[{PROG}] status after {elapsed:.1f}s", file=sys.stderr)
    print(f"  running : {len(_running)}", file=sys.stderr)
    print(f"  done    : {len(_done)}", file=sys.stderr)
    print(f"  queued  : {_queue_size}", file=sys.stderr)
    for cid, c in list(_running.items()):
        age = now - c.started
        print(f"    {cid}  pid-task={id(c.task)}  age={age:.1f}s", file=sys.stderr)
    sys.stderr.flush()


# ---------------------------------------------------------------------------
# LLM backends
# ---------------------------------------------------------------------------

async def mock_llm(prompt: str, **kwargs) -> AsyncIterator[str]:
    """Deterministic mock for testing without API keys."""
    text = f"[mock] echo of: {prompt[:60]}..."
    for word in text.split():
        yield word + " "
        await asyncio.sleep(0.02)


async def openai_llm(prompt: str, **kwargs) -> AsyncIterator[str]:
    """OpenAI-compatible streaming backend (also works with local vLLM/Ollama)."""
    try:
        from openai import AsyncOpenAI
    except ImportError:
        raise RuntimeError("pip install openai  (or use --backend mock)")

    client = AsyncOpenAI(
        api_key=os.environ.get("OPENAI_API_KEY", "sk-no-key"),
        base_url=os.environ.get("OPENAI_BASE_URL"),
    )
    model = kwargs.get("model") or os.environ.get("AIP_MODEL", "gpt-4o-mini")
    system = kwargs.get("system")
    temperature = kwargs.get("temperature", 0.7)
    max_tokens = kwargs.get("max_tokens", 1024)

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    stream = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    async for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


BACKENDS = {
    "mock": mock_llm,
    "openai": openai_llm,
}


# ---------------------------------------------------------------------------
# Core executor (main_loop shape of sshp)
# ---------------------------------------------------------------------------

PROG = "aip"
COLORS = {
    "cyan": "\033[0;36m",
    "reset": "\033[0m",
    "green": "\033[0;32m",
    "red": "\033[0;31m",
}


def debug(msg: str):
    if _opts and _opts.debug:
        print(f"[{COLORS['cyan']}{PROG}{COLORS['reset']}] {msg}", file=sys.stderr)


async def run_one(
    child: Child,
    llm: Callable,
    mode: Mode,
    anonymous: bool,
    **llm_kwargs,
) -> None:
    child.state = State.RUNNING
    child.started = time.monotonic()
    _running[child.target.id] = child
    debug(f"start {child.target.id}")

    prefix = "" if anonymous else f"{child.target.id}: "

    try:
        if mode == Mode.JOIN:
            parts = []
            async for token in llm(child.target.prompt, **llm_kwargs):
                parts.append(token)
            child.output = "".join(parts)
        else:
            async for token in llm(child.target.prompt, **llm_kwargs):
                child.tokens.append(token)
                if mode == Mode.LINE:
                    # crude line buffering: emit when we see newline or just stream
                    sys.stdout.write(prefix + token)
                    sys.stdout.flush()
                elif mode == Mode.GROUP:
                    sys.stdout.write(token)
                    sys.stdout.flush()
            if mode == Mode.LINE and child.tokens and not child.tokens[-1].endswith("\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
        child.exit_code = 0
    except Exception as e:
        child.error = str(e)
        child.exit_code = 1
        debug(f"error {child.target.id}: {e}")
        if mode != Mode.JOIN:
            print(f"{prefix}[ERROR] {e}", file=sys.stderr)
    finally:
        child.state = State.DONE
        child.finished = time.monotonic()
        del _running[child.target.id]
        _done.append(child)
        debug(f"done  {child.target.id} code={child.exit_code}")


async def main_loop(
    targets: List[Target],
    max_jobs: int,
    mode: Mode,
    llm: Callable,
    anonymous: bool = False,
    **llm_kwargs,
) -> int:
    global _queue_size, _start_time
    _start_time = time.monotonic()
    queue: asyncio.Queue[Optional[Child]] = asyncio.Queue()
    for t in targets:
        await queue.put(Child(target=t))
    _queue_size = queue.qsize()

    content_groups: Dict[str, List[str]] = {}

    async def worker():
        global _queue_size
        while True:
            child = await queue.get()
            if child is None:
                queue.task_done()
                break
            _queue_size = queue.qsize()
            await run_one(child, llm, mode, anonymous, **llm_kwargs)
            if mode == Mode.JOIN and child.exit_code == 0:
                h = hashlib.sha256(child.output.encode()).hexdigest()[:12]
                content_groups.setdefault(h, []).append(child.target.id)
            queue.task_done()
            _queue_size = queue.qsize()

    workers = [asyncio.create_task(worker()) for _ in range(max_jobs)]
    await queue.join()
    for _ in workers:
        await queue.put(None)
    await asyncio.gather(*workers)

    # join-mode final report (exact analogue of sshp -j)
    if mode == Mode.JOIN:
        for h, ids in content_groups.items():
            print(f"\n=== content {h} ({len(ids)} targets) ===")
            # find one representative
            for c in _done:
                if c.target.id == ids[0]:
                    print(c.output.rstrip())
                    break
            print("targets:", ", ".join(ids))

    failures = sum(1 for c in _done if c.exit_code != 0)
    if _opts and _opts.exit_codes:
        for c in _done:
            status = "ok" if c.exit_code == 0 else f"fail({c.exit_code})"
            print(f"{c.target.id}: {status}", file=sys.stderr)
    return 0 if failures == 0 else 1


# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------

def parse_targets(path: Optional[str], remaining: List[str]) -> List[Target]:
    """Read targets from file/stdin or treat remaining args as a single prompt template."""
    lines: List[str] = []
    if path:
        if path == "-":
            lines = [ln.rstrip("\n") for ln in sys.stdin]
        else:
            with open(path) as f:
                lines = [ln.rstrip("\n") for ln in f]
    else:
        # no -f: remaining args form the prompt template; targets come from stdin
        if not sys.stdin.isatty():
            lines = [ln.rstrip("\n") for ln in sys.stdin]
        else:
            # single synthetic target from the command itself
            if remaining:
                return [Target(id="0", prompt=" ".join(remaining))]
            return []

    targets = []
    for i, line in enumerate(lines):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # JSONL support
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                tid = str(obj.get("id", i))
                prompt = obj.get("prompt") or obj.get("text") or line
                meta = {k: v for k, v in obj.items() if k not in ("id", "prompt", "text")}
                targets.append(Target(id=tid, prompt=prompt, meta=meta))
                continue
            except json.JSONDecodeError:
                pass
        targets.append(Target(id=str(i), prompt=line))
    return targets


def apply_template(targets: List[Target], template: str) -> None:
    """If a template was given on the CLI, expand {prompt} / {id} etc."""
    if not template:
        return
    for t in targets:
        t.prompt = template.format(prompt=t.prompt, id=t.id, **t.meta)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=PROG,
        description="Parallel AI Executor (sshp logical shape for LLMs)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  # mock backend, line mode
  aip -f prompts.txt --backend mock "Answer: {prompt}"

  # stream with concurrency 8
  aip -m 8 -f prompts.txt --backend openai

  # join identical answers
  aip -j -f prompts.txt --backend mock

  # stdin targets
  echo -e "what is 2+2\\nwhat is 3+3" | aip --backend mock
""",
    )
    p.add_argument("-f", "--file", help="file of targets (one prompt per line or JSONL), default stdin")
    p.add_argument("-m", "--max-jobs", type=int, default=8, help="max concurrent requests (default 8)")
    p.add_argument("-g", "--group", action="store_true", help="group mode (stream raw by target)")
    p.add_argument("-j", "--join", action="store_true", help="join mode (group by identical content)")
    p.add_argument("-a", "--anonymous", action="store_true", help="hide target id prefix")
    p.add_argument("-e", "--exit-codes", action="store_true", help="print per-target exit status")
    p.add_argument("-d", "--debug", action="store_true", help="debug output")
    p.add_argument("-n", "--dry-run", action="store_true", help="parse only, do not call LLM")
    p.add_argument("-x", "--backend", default=os.environ.get("AIP_BACKEND", "mock"),
                   choices=list(BACKENDS), help="LLM backend (default mock)")
    p.add_argument("--model", default=None, help="model name (backend specific)")
    p.add_argument("--system", default=None, help="system prompt")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("-v", "--version", action="version", version=f"{PROG} 1.0.0")
    p.add_argument("prompt", nargs="*", help="optional prompt template; use {prompt} placeholder")
    return p


def main() -> int:
    global _opts
    parser = build_parser()
    opts = parser.parse_args()
    _opts = opts

    if opts.group and opts.join:
        print(f"{PROG}: -g and -j are mutually exclusive", file=sys.stderr)
        return 2

    mode = Mode.JOIN if opts.join else Mode.GROUP if opts.group else Mode.LINE

    targets = parse_targets(opts.file, opts.prompt)
    if not targets:
        print(f"{PROG}: no targets", file=sys.stderr)
        return 2

    template = " ".join(opts.prompt) if opts.prompt else ""
    apply_template(targets, template)

    if opts.dry_run:
        for t in targets:
            print(f"{t.id}: {t.prompt[:80]}")
        return 0

    llm = BACKENDS[opts.backend]
    llm_kwargs = {
        "model": opts.model,
        "system": opts.system,
        "temperature": opts.temperature,
        "max_tokens": opts.max_tokens,
    }

    # signal handlers (sshp SIGUSR1 / SIGTERM)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _status_handler)
    if hasattr(signal, "SIGINFO"):  # BSD
        signal.signal(signal.SIGINFO, _status_handler)

    try:
        return asyncio.run(
            main_loop(
                targets,
                max_jobs=opts.max_jobs,
                mode=mode,
                llm=llm,
                anonymous=opts.anonymous,
                **llm_kwargs,
            )
        )
    except KeyboardInterrupt:
        print(f"\n{PROG}: interrupted", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
