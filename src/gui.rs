//! Interactive text UI for managing prompts and running the parallel executor.
//! Pure stdin/stdout – no extra GUI crates required.
//! Mirrors the logical structure: target list, max-jobs, mode, backend, run.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use tokio::sync::mpsc;

use crate::core::{
	apply_template, main_loop, next_id, parse_targets_from_lines, Backend, Event, ExecutorConfig,
	LlmConfig, Mode, Target,
};

struct App {
	targets: Vec<Target>,
	template: String,
	max_jobs: usize,
	mode: Mode,
	backend: Backend,
	model: String,
	system: String,
	temperature: f32,
	max_tokens: u32,
	anonymous: bool,
}

impl App {
	fn new() -> Self {
		Self {
			targets: Vec::new(),
			template: String::new(),
			max_jobs: 8,
			mode: Mode::Line,
			backend: Backend::Mock,
			model: std::env::var("AIP_MODEL").unwrap_or_else(|_| "gpt-4o-mini".into()),
			system: String::new(),
			temperature: 0.7,
			max_tokens: 1024,
			anonymous: false,
		}
	}

	fn print_menu(&self) {
		println!();
		println!("╔══════════════════════════════════════════════╗");
		println!("║           aip – AI Parallel Executor         ║");
		println!("╚══════════════════════════════════════════════╝");
		println!(
			"  targets: {}  |  mode: {}  |  backend: {}  |  max-jobs: {}",
			self.targets.len(),
			self.mode.as_str(),
			self.backend.as_str(),
			self.max_jobs
		);
		println!();
		println!("  [1] List / edit prompts");
		println!("  [2] Add prompt(s)");
		println!("  [3] Load file (txt / JSONL)");
		println!("  [4] Set template  (current: {:?})", trunc(&self.template, 40));
		println!("  [5] Run options (mode / jobs / backend / model)");
		println!("  [6] ▶  Run");
		println!("  [7] Clear all prompts");
		println!("  [q] Quit");
		print!("\n  Choice: ");
		let _ = io::stdout().flush();
	}

	fn list_prompts(&mut self) {
		if self.targets.is_empty() {
			println!("  (no prompts yet)");
			return;
		}
		println!("  #   id    prompt");
		println!("  --- ----  ------");
		for (i, t) in self.targets.iter().enumerate() {
			println!(
				"  {:>3} {:4}  {}",
				i,
				t.id,
				trunc(&t.prompt, 70)
			);
		}
		println!();
		print!("  Enter index to edit/delete, or Enter to go back: ");
		let _ = io::stdout().flush();
		let mut line = String::new();
		if io::stdin().read_line(&mut line).is_err() {
			return;
		}
		let line = line.trim();
		if line.is_empty() {
			return;
		}
		if let Ok(idx) = line.parse::<usize>() {
			if idx >= self.targets.len() {
				println!("  invalid index");
				return;
			}
			print!("  [e]dit / [d]elete / Enter cancel: ");
			let _ = io::stdout().flush();
			let mut cmd = String::new();
			let _ = io::stdin().read_line(&mut cmd);
			match cmd.trim() {
				"d" | "D" => {
					self.targets.remove(idx);
					println!("  deleted");
				}
				"e" | "E" => {
					print!("  new text: ");
					let _ = io::stdout().flush();
					let mut text = String::new();
					let _ = io::stdin().read_line(&mut text);
					let text = text.trim().to_string();
					if !text.is_empty() {
						self.targets[idx].prompt = text;
						println!("  updated");
					}
				}
				_ => {}
			}
		}
	}

	fn add_prompts(&mut self) {
		println!("  Enter prompts (one per line). Empty line finishes:");
		let stdin = io::stdin();
		for line in stdin.lock().lines() {
			let Ok(line) = line else { break };
			let line = line.trim().to_string();
			if line.is_empty() {
				break;
			}
			if line.starts_with('#') {
				continue;
			}
			let id = next_id(&self.targets);
			self.targets.push(Target::new(id, line));
			println!("    + id={}", self.targets.last().unwrap().id);
		}
		println!("  now {} prompt(s)", self.targets.len());
	}

	fn load_file(&mut self) {
		print!("  Path: ");
		let _ = io::stdout().flush();
		let mut path = String::new();
		if io::stdin().read_line(&mut path).is_err() {
			return;
		}
		let path = PathBuf::from(path.trim());
		match std::fs::read_to_string(&path) {
			Ok(content) => {
				let lines: Vec<String> = content.lines().map(|s| s.to_string()).collect();
				let parsed = parse_targets_from_lines(&lines);
				let n = parsed.len();
				self.targets.extend(parsed);
				println!("  loaded {} target(s) from {:?}", n, path);
			}
			Err(e) => println!("  error: {}", e),
		}
	}

	fn set_template(&mut self) {
		println!("  Current template: {:?}", self.template);
		println!("  Use {{prompt}} and {{id}} placeholders. Empty clears.");
		print!("  New template: ");
		let _ = io::stdout().flush();
		let mut t = String::new();
		let _ = io::stdin().read_line(&mut t);
		self.template = t.trim().to_string();
		println!("  template set");
	}

	fn run_options(&mut self) {
		loop {
			println!();
			println!("  --- Run options ---");
			println!("  [m] mode        = {}", self.mode.as_str());
			println!("  [j] max-jobs    = {}", self.max_jobs);
			println!("  [b] backend     = {}", self.backend.as_str());
			println!("  [o] model       = {}", self.model);
			println!("  [s] system      = {:?}", trunc(&self.system, 40));
			println!("  [t] temperature = {}", self.temperature);
			println!("  [n] max-tokens  = {}", self.max_tokens);
			println!("  [a] anonymous   = {}", self.anonymous);
			println!("  [q] back");
			print!("  Choice: ");
			let _ = io::stdout().flush();
			let mut c = String::new();
			if io::stdin().read_line(&mut c).is_err() {
				return;
			}
			match c.trim() {
				"m" | "M" => {
					print!("  mode [line|group|join]: ");
					let _ = io::stdout().flush();
					let mut v = String::new();
					let _ = io::stdin().read_line(&mut v);
					match v.trim() {
						"line" => self.mode = Mode::Line,
						"group" => self.mode = Mode::Group,
						"join" => self.mode = Mode::Join,
						_ => println!("  unknown"),
					}
				}
				"j" | "J" => {
					print!("  max-jobs: ");
					let _ = io::stdout().flush();
					let mut v = String::new();
					let _ = io::stdin().read_line(&mut v);
					if let Ok(n) = v.trim().parse::<usize>() {
						self.max_jobs = n.max(1);
					}
				}
				"b" | "B" => {
					print!("  backend [mock|openai]: ");
					let _ = io::stdout().flush();
					let mut v = String::new();
					let _ = io::stdin().read_line(&mut v);
					match v.trim() {
						"mock" => self.backend = Backend::Mock,
						"openai" => self.backend = Backend::OpenAI,
						_ => println!("  unknown"),
					}
				}
				"o" | "O" => {
					print!("  model: ");
					let _ = io::stdout().flush();
					let mut v = String::new();
					let _ = io::stdin().read_line(&mut v);
					let v = v.trim();
					if !v.is_empty() {
						self.model = v.to_string();
					}
				}
				"s" | "S" => {
					print!("  system prompt: ");
					let _ = io::stdout().flush();
					let mut v = String::new();
					let _ = io::stdin().read_line(&mut v);
					self.system = v.trim().to_string();
				}
				"t" | "T" => {
					print!("  temperature: ");
					let _ = io::stdout().flush();
					let mut v = String::new();
					let _ = io::stdin().read_line(&mut v);
					if let Ok(n) = v.trim().parse::<f32>() {
						self.temperature = n;
					}
				}
				"n" | "N" => {
					print!("  max-tokens: ");
					let _ = io::stdout().flush();
					let mut v = String::new();
					let _ = io::stdin().read_line(&mut v);
					if let Ok(n) = v.trim().parse::<u32>() {
						self.max_tokens = n;
					}
				}
				"a" | "A" => {
					self.anonymous = !self.anonymous;
					println!("  anonymous = {}", self.anonymous);
				}
				"q" | "Q" | "" => return,
				_ => println!("  ?"),
			}
		}
	}

	fn run(&mut self) {
		if self.targets.is_empty() {
			println!("  no targets – add some first");
			return;
		}

		let mut targets = self.targets.clone();
		if !self.template.is_empty() {
			apply_template(&mut targets, &self.template);
		}

		let cfg = ExecutorConfig {
			max_jobs: self.max_jobs.max(1),
			mode: self.mode,
			anonymous: self.anonymous,
			llm: LlmConfig {
				backend: self.backend,
				model: self.model.clone(),
				system: if self.system.is_empty() {
					None
				} else {
					Some(self.system.clone())
				},
				temperature: self.temperature,
				max_tokens: self.max_tokens,
				api_key: std::env::var("OPENAI_API_KEY").ok(),
				base_url: std::env::var("OPENAI_BASE_URL").ok(),
			},
		};

		println!(
			"\n  ▶ running {} target(s)  mode={}  backend={}  max-jobs={}\n",
			targets.len(),
			cfg.mode.as_str(),
			cfg.llm.backend.as_str(),
			cfg.max_jobs
		);

		let (tx, mut rx) = mpsc::unbounded_channel();
		let rt = tokio::runtime::Runtime::new().expect("runtime");
		let mode = cfg.mode;

		let code = rt.block_on(async {
			let exec = tokio::spawn(async move { main_loop(targets, cfg, tx).await });

			while let Some(ev) = rx.recv().await {
				match ev {
					Event::Started { id } => {
						eprintln!("  ▶ start {}", id);
					}
					Event::Token { token, .. } => {
						if mode != Mode::Join {
							print!("{}", token);
							let _ = io::stdout().flush();
						}
					}
					Event::Finished {
						id,
						exit_code,
						duration_ms,
						error,
						..
					} => {
						let status = if exit_code == 0 { "ok" } else { "FAIL" };
						eprintln!(
							"  ■ done {} {} ({} ms){}",
							id,
							status,
							duration_ms,
							error.map(|e| format!("  {}", e)).unwrap_or_default()
						);
					}
					Event::Status {
						running,
						done,
						queued,
					} => {
						eprint!(
							"\r  status  run={} done={} queue={}   ",
							running, done, queued
						);
						let _ = io::stderr().flush();
					}
					Event::AllDone {
						failures,
						groups,
						group_outputs,
					} => {
						eprintln!();
						if mode == Mode::Join {
							for (h, ids) in &groups {
								println!(
									"\n=== content {} ({} targets) ===",
									h,
									ids.len()
								);
								if let Some(out) = group_outputs.get(h) {
									println!("{}", out.trim_end());
								}
								println!("targets: {}", ids.join(", "));
							}
						}
						if failures == 0 {
							println!("\n  ✓ all done");
						} else {
							println!("\n  done with {} failure(s)", failures);
						}
					}
				}
			}

			exec.await.unwrap_or(1)
		});

		println!("  exit code: {}", code);
	}
}

fn trunc(s: &str, n: usize) -> String {
	if s.chars().count() <= n {
		s.to_string()
	} else {
		let t: String = s.chars().take(n.saturating_sub(1)).collect();
		format!("{}…", t)
	}
}

/// Interactive prompt manager + runner.
pub fn run_gui() {
	let mut app = App::new();
	println!("aip interactive UI  (type numbers from the menu)");

	loop {
		app.print_menu();
		let mut choice = String::new();
		if io::stdin().read_line(&mut choice).is_err() {
			break;
		}
		match choice.trim() {
			"1" => app.list_prompts(),
			"2" => app.add_prompts(),
			"3" => app.load_file(),
			"4" => app.set_template(),
			"5" => app.run_options(),
			"6" => app.run(),
			"7" => {
				app.targets.clear();
				println!("  cleared");
			}
			"q" | "Q" | "quit" | "exit" => {
				println!("  bye");
				break;
			}
			_ => println!("  unknown choice"),
		}
	}
}