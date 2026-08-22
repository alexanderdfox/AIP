//! aip – AI Parallel Executor
//!
//! Logical rewrite of sshp for AI inference, with interactive UI for prompts.
//!
//! Usage (CLI, same shape as the Python original):
//!   aip [-m maxjobs] [-f file] [--mode line|group|join] [template]
//!   echo -e "prompt one\nprompt two" | aip -m 4 "Summarize: {prompt}"
//!
//! Interactive UI:
//!   aip --gui
//!
//! Backends:
//!   mock   – deterministic local echo (default, no deps)
//!   openai – OpenAI-compatible via `curl` (needs curl + OPENAI_API_KEY)

mod core;
mod gui;

use std::io::{self, BufRead};
use std::path::PathBuf;
use std::process;

use clap::{Parser, ValueEnum};
use tokio::sync::mpsc;

use core::{
	apply_template, main_loop, parse_targets_from_lines, Backend, Event, ExecutorConfig, LlmConfig,
	Mode, Target,
};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliMode {
	Line,
	Group,
	Join,
}

impl From<CliMode> for Mode {
	fn from(m: CliMode) -> Self {
		match m {
			CliMode::Line => Mode::Line,
			CliMode::Group => Mode::Group,
			CliMode::Join => Mode::Join,
		}
	}
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliBackend {
	Mock,
	Openai,
}

impl From<CliBackend> for Backend {
	fn from(b: CliBackend) -> Self {
		match b {
			CliBackend::Mock => Backend::Mock,
			CliBackend::Openai => Backend::OpenAI,
		}
	}
}

#[derive(Parser, Debug)]
#[command(
	name = "aip",
	version = "1.0.0",
	about = "Parallel AI Executor (sshp logical shape for LLMs) with interactive prompt UI"
)]
struct Args {
	/// Launch the interactive prompt manager
	#[arg(long)]
	gui: bool,

	/// File of targets (one prompt per line or JSONL); "-" = stdin
	#[arg(short = 'f', long = "file")]
	file: Option<PathBuf>,

	/// Max concurrent requests
	#[arg(short = 'm', long = "max-jobs", default_value_t = 8)]
	max_jobs: usize,

	/// Group mode (stream raw by target)
	#[arg(short = 'g', long = "group")]
	group: bool,

	/// Join mode (group by identical content)
	#[arg(short = 'j', long = "join")]
	join: bool,

	/// Explicit mode (overrides -g / -j)
	#[arg(long = "mode", value_enum)]
	mode: Option<CliMode>,

	/// Hide target id prefix
	#[arg(short = 'a', long = "anonymous")]
	anonymous: bool,

	/// Print per-target exit status
	#[arg(short = 'e', long = "exit-codes")]
	exit_codes: bool,

	/// Debug output
	#[arg(short = 'd', long = "debug")]
	debug: bool,

	/// Parse only, do not call LLM
	#[arg(short = 'n', long = "dry-run")]
	dry_run: bool,

	/// LLM backend
	#[arg(short = 'x', long = "backend", value_enum, default_value_t = CliBackend::Mock)]
	backend: CliBackend,

	/// Model name (backend specific)
	#[arg(long)]
	model: Option<String>,

	/// System prompt
	#[arg(long)]
	system: Option<String>,

	/// Temperature
	#[arg(long, default_value_t = 0.7)]
	temperature: f32,

	/// Max tokens
	#[arg(long, default_value_t = 1024)]
	max_tokens: u32,

	/// Optional prompt template; use {prompt} placeholder
	#[arg(trailing_var_arg = true)]
	prompt: Vec<String>,
}

fn read_lines_from_file(path: &PathBuf) -> io::Result<Vec<String>> {
	if path.as_os_str() == "-" {
		let stdin = io::stdin();
		Ok(stdin.lock().lines().collect::<Result<Vec<_>, _>>()?)
	} else {
		let content = std::fs::read_to_string(path)?;
		Ok(content.lines().map(|s| s.to_string()).collect())
	}
}

fn stdin_is_tty() -> bool {
	std::io::IsTerminal::is_terminal(&std::io::stdin())
}

fn parse_cli_targets(args: &Args) -> Result<Vec<Target>, String> {
	let lines = if let Some(ref path) = args.file {
		read_lines_from_file(path).map_err(|e| e.to_string())?
	} else if !stdin_is_tty() {
		let stdin = io::stdin();
		stdin
			.lock()
			.lines()
			.collect::<Result<Vec<_>, _>>()
			.map_err(|e| e.to_string())?
	} else if !args.prompt.is_empty() {
		return Ok(vec![Target::new("0", args.prompt.join(" "))]);
	} else {
		return Err("no targets".into());
	};

	let mut targets = parse_targets_from_lines(&lines);
	if targets.is_empty() {
		return Err("no targets".into());
	}

	let template = if args.file.is_some() || !stdin_is_tty() {
		args.prompt.join(" ")
	} else {
		String::new()
	};
	apply_template(&mut targets, &template);
	Ok(targets)
}

fn run_cli(args: Args) -> i32 {
	if args.group && args.join {
		eprintln!("aip: -g and -j are mutually exclusive");
		return 2;
	}

	let mode = if let Some(m) = args.mode {
		m.into()
	} else if args.join {
		Mode::Join
	} else if args.group {
		Mode::Group
	} else {
		Mode::Line
	};

	let targets = match parse_cli_targets(&args) {
		Ok(t) => t,
		Err(e) => {
			eprintln!("aip: {}", e);
			return 2;
		}
	};

	if args.dry_run {
		for t in &targets {
			let preview: String = t.prompt.chars().take(80).collect();
			println!("{}: {}", t.id, preview);
		}
		return 0;
	}

	let model = args
		.model
		.unwrap_or_else(|| std::env::var("AIP_MODEL").unwrap_or_else(|_| "gpt-4o-mini".into()));
	let llm = LlmConfig {
		backend: args.backend.into(),
		model,
		system: args.system,
		temperature: args.temperature,
		max_tokens: args.max_tokens,
		api_key: std::env::var("OPENAI_API_KEY").ok(),
		base_url: std::env::var("OPENAI_BASE_URL").ok(),
	};

	let cfg = ExecutorConfig {
		max_jobs: args.max_jobs.max(1),
		mode,
		anonymous: args.anonymous,
		llm,
	};

	let (tx, mut rx) = mpsc::unbounded_channel::<Event>();
	let debug = args.debug;
	let exit_codes = args.exit_codes;
	let mode_for_print = mode;
	let anonymous = args.anonymous;

	let rt = tokio::runtime::Runtime::new().expect("runtime");
	let code = rt.block_on(async {
		let exec = tokio::spawn(async move { main_loop(targets, cfg, tx).await });

		while let Some(ev) = rx.recv().await {
			match ev {
				Event::Started { id } => {
					if debug {
						eprintln!("[aip] start {}", id);
					}
				}
				Event::Token { token, .. } => {
					if mode_for_print != Mode::Join {
						print!("{}", token);
						let _ = io::Write::flush(&mut io::stdout());
					}
				}
				Event::Finished {
					id,
					exit_code,
					error,
					..
				} => {
					if debug {
						eprintln!("[aip] done  {} code={}", id, exit_code);
					}
					if let Some(e) = error {
						if mode_for_print != Mode::Join {
							let prefix = if anonymous {
								String::new()
							} else {
								format!("{}: ", id)
							};
							eprintln!("{}[ERROR] {}", prefix, e);
						}
					}
					if exit_codes {
						let status = if exit_code == 0 {
							"ok".into()
						} else {
							format!("fail({})", exit_code)
						};
						eprintln!("{}: {}", id, status);
					}
				}
				Event::Status {
					running,
					done,
					queued,
				} => {
					if debug {
						eprintln!(
							"[aip] status running={} done={} queued={}",
							running, done, queued
						);
					}
				}
				Event::AllDone {
					failures,
					groups,
					group_outputs,
				} => {
					if mode_for_print == Mode::Join {
						for (h, ids) in &groups {
							println!("\n=== content {} ({} targets) ===", h, ids.len());
							if let Some(out) = group_outputs.get(h) {
								println!("{}", out.trim_end());
							}
							println!("targets: {}", ids.join(", "));
						}
					}
					if debug {
						eprintln!("[aip] all done failures={}", failures);
					}
				}
			}
		}

		exec.await.unwrap_or(1)
	});

	code
}

fn main() {
	let args = Args::parse();

	if args.gui {
		gui::run_gui();
		return;
	}

	let code = run_cli(args);
	process::exit(code);
}