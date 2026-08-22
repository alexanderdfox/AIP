//! Core parallel executor – mirrors the Python aip logical structure.
//!
//! Types (Target / Child / State / Mode), worker pool with hard max-jobs,
//! three output modes (LINE / GROUP / JOIN), mock + OpenAI backends,
//! content-hash joining, aggregate exit status.

use std::collections::{HashMap, HashSet};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::{mpsc, Mutex, Semaphore};
use tokio::task::JoinHandle;

// ---------------------------------------------------------------------------
// Types (mirror Host / ChildProcess / FdEvent)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
	Ready,
	Running,
	Done,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
	Line,
	Group,
	Join,
}

impl Mode {
	pub fn as_str(&self) -> &'static str {
		match self {
			Mode::Line => "line",
			Mode::Group => "group",
			Mode::Join => "join",
		}
	}
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Target {
	pub id: String,
	pub prompt: String,
	#[serde(default)]
	pub meta: HashMap<String, serde_json::Value>,
}

impl Target {
	pub fn new(id: impl Into<String>, prompt: impl Into<String>) -> Self {
		Self {
			id: id.into(),
			prompt: prompt.into(),
			meta: HashMap::new(),
		}
	}
}

#[derive(Debug, Clone)]
pub struct Child {
	pub target: Target,
	pub state: State,
	pub output: String,
	pub tokens: Vec<String>,
	pub exit_code: i32,
	pub started: Option<Instant>,
	pub finished: Option<Instant>,
	pub error: Option<String>,
}

impl Child {
	pub fn new(target: Target) -> Self {
		Self {
			target,
			state: State::Ready,
			output: String::new(),
			tokens: Vec::new(),
			exit_code: -1,
			started: None,
			finished: None,
			error: None,
		}
	}
}

// ---------------------------------------------------------------------------
// LLM backends
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
	Mock,
	OpenAI,
}

impl Backend {
	pub fn as_str(&self) -> &'static str {
		match self {
			Backend::Mock => "mock",
			Backend::OpenAI => "openai",
		}
	}
}

#[derive(Debug, Clone)]
pub struct LlmConfig {
	pub backend: Backend,
	pub model: String,
	pub system: Option<String>,
	pub temperature: f32,
	pub max_tokens: u32,
	pub api_key: Option<String>,
	pub base_url: Option<String>,
}

impl Default for LlmConfig {
	fn default() -> Self {
		Self {
			backend: Backend::Mock,
			model: std::env::var("AIP_MODEL").unwrap_or_else(|_| "gpt-4o-mini".into()),
			system: None,
			temperature: 0.7,
			max_tokens: 1024,
			api_key: std::env::var("OPENAI_API_KEY").ok(),
			base_url: std::env::var("OPENAI_BASE_URL").ok(),
		}
	}
}

/// Streaming token iterator (async).
pub type TokenStream =
	std::pin::Pin<Box<dyn futures_core::Stream<Item = Result<String, String>> + Send>>;

pub async fn mock_llm(prompt: &str, _cfg: &LlmConfig) -> TokenStream {
	let text = format!(
		"[mock] echo of: {}...",
		&prompt[..prompt.len().min(60)]
	);
	let words: Vec<String> = text
		.split_whitespace()
		.map(|w| format!("{} ", w))
		.collect();
	Box::pin(async_stream::stream! {
		for w in words {
			tokio::time::sleep(std::time::Duration::from_millis(20)).await;
			yield Ok(w);
		}
	})
}

/// OpenAI-compatible backend via `curl` (no extra HTTP crate required).
/// Collects the full non-streaming response, then yields it word-by-word
/// so LINE/GROUP/JOIN modes still work.
pub async fn openai_llm(prompt: &str, cfg: &LlmConfig) -> TokenStream {
	let api_key = cfg
		.api_key
		.clone()
		.unwrap_or_else(|| "sk-no-key".into());
	let base = cfg
		.base_url
		.clone()
		.unwrap_or_else(|| "https://api.openai.com/v1".into());

	let mut messages = Vec::new();
	if let Some(sys) = &cfg.system {
		messages.push(serde_json::json!({
			"role": "system",
			"content": sys
		}));
	}
	messages.push(serde_json::json!({
		"role": "user",
		"content": prompt
	}));

	let body = serde_json::json!({
		"model": cfg.model,
		"messages": messages,
		"temperature": cfg.temperature,
		"max_tokens": cfg.max_tokens,
		"stream": false
	});

	let url = format!("{}/chat/completions", base.trim_end_matches('/'));
	let body_str = body.to_string();
	let prompt_owned = prompt.to_string();

	Box::pin(async_stream::stream! {
		let result = tokio::task::spawn_blocking(move || {
			let output = Command::new("curl")
				.args([
					"-sS",
					"-X", "POST",
					&url,
					"-H", &format!("Authorization: Bearer {}", api_key),
					"-H", "Content-Type: application/json",
					"-d", &body_str,
				])
				.output();

			match output {
				Ok(o) if o.status.success() => {
					let text = String::from_utf8_lossy(&o.stdout).to_string();
					match serde_json::from_str::<serde_json::Value>(&text) {
						Ok(v) => {
							if let Some(content) = v
								.pointer("/choices/0/message/content")
								.and_then(|c| c.as_str())
							{
								Ok(content.to_string())
							} else if let Some(err) = v.pointer("/error/message").and_then(|e| e.as_str()) {
								Err(format!("API error: {}", err))
							} else {
								Err(format!("unexpected response: {}", &text[..text.len().min(200)]))
							}
						}
						Err(e) => Err(format!("json parse: {} — {}", e, &text[..text.len().min(120)])),
					}
				}
				Ok(o) => {
					let err = String::from_utf8_lossy(&o.stderr);
					Err(format!("curl exit {}: {}", o.status, err))
				}
				Err(e) => Err(format!(
					"curl not available or failed ({}) — install curl, or use --backend mock. prompt was: {}",
					e,
					&prompt_owned[..prompt_owned.len().min(40)]
				)),
			}
		})
		.await;

		match result {
			Ok(Ok(content)) => {
				for word in content.split_inclusive(char::is_whitespace) {
					if !word.is_empty() {
						tokio::time::sleep(std::time::Duration::from_millis(8)).await;
						yield Ok(word.to_string());
					}
				}
			}
			Ok(Err(e)) => yield Err(e),
			Err(e) => yield Err(format!("join error: {}", e)),
		}
	})
}

pub async fn run_llm(prompt: &str, cfg: &LlmConfig) -> TokenStream {
	match cfg.backend {
		Backend::Mock => mock_llm(prompt, cfg).await,
		Backend::OpenAI => openai_llm(prompt, cfg).await,
	}
}

// ---------------------------------------------------------------------------
// Runtime events (for GUI / status / CLI streaming)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum Event {
	Started {
		id: String,
	},
	Token {
		id: String,
		token: String,
	},
	Finished {
		id: String,
		exit_code: i32,
		output: String,
		error: Option<String>,
		duration_ms: u64,
	},
	Status {
		running: usize,
		done: usize,
		queued: usize,
	},
	AllDone {
		failures: usize,
		groups: HashMap<String, Vec<String>>,
		group_outputs: HashMap<String, String>,
	},
}

// ---------------------------------------------------------------------------
// Core executor (main_loop shape of sshp)
// ---------------------------------------------------------------------------

pub struct ExecutorConfig {
	pub max_jobs: usize,
	pub mode: Mode,
	pub anonymous: bool,
	pub llm: LlmConfig,
}

impl Default for ExecutorConfig {
	fn default() -> Self {
		Self {
			max_jobs: 8,
			mode: Mode::Line,
			anonymous: false,
			llm: LlmConfig::default(),
		}
	}
}

/// Run the parallel job set. Sends progress via `tx`.
/// Returns overall exit code (0 = all ok, 1 = any failure).
pub async fn main_loop(
	targets: Vec<Target>,
	cfg: ExecutorConfig,
	tx: mpsc::UnboundedSender<Event>,
) -> i32 {
	let total = targets.len();
	if total == 0 {
		let _ = tx.send(Event::AllDone {
			failures: 0,
			groups: HashMap::new(),
			group_outputs: HashMap::new(),
		});
		return 0;
	}

	let semaphore = Arc::new(Semaphore::new(cfg.max_jobs));
	let done_count = Arc::new(AtomicUsize::new(0));
	let running_count = Arc::new(AtomicUsize::new(0));
	let results: Arc<Mutex<Vec<Child>>> = Arc::new(Mutex::new(Vec::with_capacity(total)));
	let content_groups: Arc<Mutex<HashMap<String, Vec<String>>>> =
		Arc::new(Mutex::new(HashMap::new()));
	let group_outputs: Arc<Mutex<HashMap<String, String>>> =
		Arc::new(Mutex::new(HashMap::new()));

	let mut handles: Vec<JoinHandle<()>> = Vec::with_capacity(total);

	for target in targets {
		let sem = semaphore.clone();
		let tx = tx.clone();
		let results = results.clone();
		let content_groups = content_groups.clone();
		let group_outputs = group_outputs.clone();
		let done_count = done_count.clone();
		let running_count = running_count.clone();
		let mode = cfg.mode;
		let llm_cfg = cfg.llm.clone();
		let anonymous = cfg.anonymous;
		let total_n = total;

		let handle = tokio::spawn(async move {
			let _permit = sem.acquire().await.expect("semaphore closed");

			let mut child = Child::new(target);
			child.state = State::Running;
			child.started = Some(Instant::now());
			running_count.fetch_add(1, Ordering::SeqCst);

			let id = child.target.id.clone();
			let _ = tx.send(Event::Started { id: id.clone() });
			let _ = tx.send(Event::Status {
				running: running_count.load(Ordering::SeqCst),
				done: done_count.load(Ordering::SeqCst),
				queued: total_n
					.saturating_sub(running_count.load(Ordering::SeqCst))
					.saturating_sub(done_count.load(Ordering::SeqCst)),
			});

			let prefix = if anonymous {
				String::new()
			} else {
				format!("{}: ", id)
			};

			let mut stream = run_llm(&child.target.prompt, &llm_cfg).await;
			let mut ok = true;

			match mode {
				Mode::Join => {
					let mut parts = Vec::new();
					while let Some(item) = stream.next().await {
						match item {
							Ok(tok) => parts.push(tok),
							Err(e) => {
								child.error = Some(e.clone());
								ok = false;
								let _ = tx.send(Event::Token {
									id: id.clone(),
									token: format!("[ERROR] {}", e),
								});
								break;
							}
						}
					}
					child.output = parts.concat();
				}
				Mode::Line | Mode::Group => {
					while let Some(item) = stream.next().await {
						match item {
							Ok(tok) => {
								child.tokens.push(tok.clone());
								let display = if mode == Mode::Line {
									format!("{}{}", prefix, tok)
								} else {
									tok
								};
								let _ = tx.send(Event::Token {
									id: id.clone(),
									token: display,
								});
							}
							Err(e) => {
								child.error = Some(e.clone());
								ok = false;
								let _ = tx.send(Event::Token {
									id: id.clone(),
									token: format!("{}[ERROR] {}", prefix, e),
								});
								break;
							}
						}
					}
					if mode == Mode::Line {
						if let Some(last) = child.tokens.last() {
							if !last.ends_with('\n') {
								let _ = tx.send(Event::Token {
									id: id.clone(),
									token: "\n".into(),
								});
							}
						}
					}
					child.output = child.tokens.concat();
				}
			}

			child.exit_code = if ok { 0 } else { 1 };
			child.state = State::Done;
			child.finished = Some(Instant::now());
			let duration_ms = child
				.started
				.map(|s| s.elapsed().as_millis() as u64)
				.unwrap_or(0);

			if mode == Mode::Join && child.exit_code == 0 {
				let mut hasher = Sha256::new();
				hasher.update(child.output.as_bytes());
				let h = hex::encode(hasher.finalize());
				let h12 = h[..12].to_string();
				{
					let mut g = content_groups.lock().await;
					g.entry(h12.clone()).or_default().push(id.clone());
				}
				{
					let mut o = group_outputs.lock().await;
					o.entry(h12).or_insert_with(|| child.output.clone());
				}
			}

			running_count.fetch_sub(1, Ordering::SeqCst);
			done_count.fetch_add(1, Ordering::SeqCst);

			let _ = tx.send(Event::Finished {
				id: id.clone(),
				exit_code: child.exit_code,
				output: child.output.clone(),
				error: child.error.clone(),
				duration_ms,
			});
			let _ = tx.send(Event::Status {
				running: running_count.load(Ordering::SeqCst),
				done: done_count.load(Ordering::SeqCst),
				queued: total_n
					.saturating_sub(running_count.load(Ordering::SeqCst))
					.saturating_sub(done_count.load(Ordering::SeqCst)),
			});

			results.lock().await.push(child);
		});

		handles.push(handle);
	}

	for h in handles {
		let _ = h.await;
	}

	let failures = results
		.lock()
		.await
		.iter()
		.filter(|c| c.exit_code != 0)
		.count();

	let groups = content_groups.lock().await.clone();
	let group_outputs = group_outputs.lock().await.clone();

	let _ = tx.send(Event::AllDone {
		failures,
		groups,
		group_outputs,
	});

	if failures == 0 {
		0
	} else {
		1
	}
}

// ---------------------------------------------------------------------------
// Input parsing (same shape as Python)
// ---------------------------------------------------------------------------

pub fn parse_targets_from_lines(lines: &[String]) -> Vec<Target> {
	let mut targets = Vec::new();
	for (i, line) in lines.iter().enumerate() {
		let line = line.trim();
		if line.is_empty() || line.starts_with('#') {
			continue;
		}
		if line.starts_with('{') {
			if let Ok(obj) = serde_json::from_str::<serde_json::Value>(line) {
				let tid = obj
					.get("id")
					.and_then(|v| v.as_str())
					.map(|s| s.to_string())
					.unwrap_or_else(|| i.to_string());
				let prompt = obj
					.get("prompt")
					.or_else(|| obj.get("text"))
					.and_then(|v| v.as_str())
					.unwrap_or(line)
					.to_string();
				let mut meta = HashMap::new();
				if let Some(map) = obj.as_object() {
					for (k, v) in map {
						if k != "id" && k != "prompt" && k != "text" {
							meta.insert(k.clone(), v.clone());
						}
					}
				}
				targets.push(Target {
					id: tid,
					prompt,
					meta,
				});
				continue;
			}
		}
		targets.push(Target::new(i.to_string(), line));
	}
	targets
}

pub fn apply_template(targets: &mut [Target], template: &str) {
	if template.is_empty() {
		return;
	}
	for t in targets.iter_mut() {
		let mut result = template.to_string();
		result = result.replace("{prompt}", &t.prompt);
		result = result.replace("{id}", &t.id);
		for (k, v) in &t.meta {
			let placeholder = format!("{{{}}}", k);
			let val = match v {
				serde_json::Value::String(s) => s.clone(),
				other => other.to_string(),
			};
			result = result.replace(&placeholder, &val);
		}
		t.prompt = result;
	}
}

/// Unique ids helper (avoid collisions when user adds many prompts).
pub fn next_id(existing: &[Target]) -> String {
	let used: HashSet<&str> = existing.iter().map(|t| t.id.as_str()).collect();
	let mut i = 0usize;
	loop {
		let cand = i.to_string();
		if !used.contains(cand.as_str()) {
			return cand;
		}
		i += 1;
	}
}