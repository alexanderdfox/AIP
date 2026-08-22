# aip – AI Parallel Executor (Rust)

Logical rewrite of [sshp](https://github.com/bahamas10/sshp) for AI inference, ported from the Python `aip.py` reference while **keeping the same control-flow shape**:

| Concept (sshp / Python aip) | Rust implementation |
|-----------------------------|---------------------|
| Host / Target list          | `Target`            |
| ChildProcess                | `Child` + `State`   |
| max-jobs concurrency        | `tokio::sync::Semaphore` |
| LINE / GROUP / JOIN modes   | `Mode` enum + same output semantics |
| content-hash join (`-j`)    | SHA-256 first 12 hex chars |
| mock + OpenAI backends      | `mock_llm` / `openai_llm` (curl) |
| SIGUSR1 status              | `Event::Status` stream |
| aggregate exit status       | `0` if all ok else `1` |

## Features

- **CLI** – drop-in shape of the Python tool  
  `aip -m 8 -f prompts.txt --backend mock "Answer: {prompt}"`
- **Interactive UI** (`--gui`) – add / edit / load prompts, set mode & backend, run
- **JSONL targets** – `{"id":"…","prompt":"…", …}`
- **Template expansion** – `{prompt}`, `{id}`, and any JSONL meta keys
- **Backends**
  - `mock` – deterministic local stream (default, zero network)
  - `openai` – OpenAI-compatible Chat Completions via `curl`  
    (`OPENAI_API_KEY`, optional `OPENAI_BASE_URL` / `AIP_MODEL`)

## Build

Requires **Rust 1.70+** (edition 2021) and a normal crates.io index:

```bash
cd aip-rs
cargo build --release
# binary: target/release/aip
```

Optional: `curl` on `$PATH` when using `--backend openai`.

## CLI examples

```bash
# mock, line mode
echo -e "what is 2+2\nwhat is 3+3" | ./aip --backend mock

# concurrency 4 + template
./aip -m 4 -f prompts.txt --backend mock "Summarize in one sentence: {prompt}"

# join identical answers
./aip -j -f prompts.txt --backend mock

# dry-run parse
./aip -n -f prompts.txt

# real OpenAI-compatible endpoint
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.openai.com/v1   # or local vLLM / Ollama
./aip -m 8 -f prompts.txt -x openai --model gpt-4o-mini
```

## Interactive UI

```bash
./aip --gui
```

Menu-driven flow:

1. List / edit prompts  
2. Add prompt(s) (multi-line, empty line ends)  
3. Load file (txt / JSONL)  
4. Set template  
5. Run options (mode, max-jobs, backend, model, …)  
6. ▶ Run  
7. Clear  

## Layout

```
src/
  core.rs   # Target, Child, Mode, backends, main_loop, parse/apply_template
  gui.rs    # interactive prompt manager
  main.rs   # clap CLI + --gui entry
```

The async worker pool, event channel, and JOIN grouping logic are intentionally kept isomorphic to the Python original so behaviour stays predictable when switching languages.
