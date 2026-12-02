mod args;
mod commands;
mod output;

use args::{Args, Command};
use clap::Parser;

fn main() {
    let args = Args::parse();

    let result = match &args.command {
        Command::Normalize(n_args) => commands::normalize::run(n_args, args.quiet),
    };

    if let Err(e) = result {
        eprintln!("Error: {e:#}");
        std::process::exit(1);
    }
}
