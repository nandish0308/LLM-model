"""
cli.py  --  India States LLM  --  Command-Line Interface

Fully offline. Uses our custom-trained Transformer model.

Commands:
  python cli.py               -> interactive chat  (default)
  python cli.py ask "..."     -> one-shot question
  python cli.py list-states   -> tabular state list
  python cli.py info "State"  -> full details for one state
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt
from rich import box

console = Console()

BANNER = """
╔══════════════════════════════════════════════════════════════════╗
║                    India States LLM                              ║
╠══════════════════════════════════════════════════════════════════╣
║  Type  'help'   for example questions                            ║
║  Type  'quit'   to exit                                          ║
╚══════════════════════════════════════════════════════════════════╝
"""

EXAMPLES = [
    ("Capitals",   "What is the capital of Gujarat?"),
    ("Capitals",   "Ahmedabad is capital of which state?"),
    ("Capitals",   "Capital of Kerala?"),
    ("Population", "Population of Maharashtra?"),
    ("Population", "Which is the most populated state?"),
    ("Population", "States with population more than 50 million?"),
    # ("Area",       "Area of Rajasthan?"),
    # ("Area",       "Which is the largest state in India?"),
    # ("Area",       "Which states have area less than 10000 sq km?"),
    # ("Region",     "Which states are in South India?"),
    # ("Region",     "Is Goa a state or union territory?"),
    # ("Literacy",   "Literacy rate of Kerala?"),
    ("Full Info",  "Tell me about Gujarat."),
    ("Full Info",  "Describe Maharashtra."),
]


def print_help():
    t = Table(
        title="Example Questions",
        box=box.SIMPLE_HEAVY,
        header_style="bold magenta",
    )
    t.add_column("Category", style="cyan", width=14)
    t.add_column("Question",  style="white")

    last = None
    for cat, q in EXAMPLES:
        t.add_row(
            f"[bold]{cat}[/bold]" if cat != last else "",
            f"[green]{q}[/green]",
        )
        last = cat
    console.print(t)


def _load_engine():
    """Load inference engine once and cache it."""
    try:
        from src.inference import InferenceEngine
        engine = InferenceEngine(
            checkpoint_dir=os.getenv("CHECKPOINT_DIR", "./models/checkpoints"),
            tokenizer_dir ="./models/tokenizer",
        )
        return engine
    except FileNotFoundError as e:
        console.print(f"\n[red bold]Model not found:[/red bold] {e}")
        console.print(
            "\n[yellow]Run training first:[/yellow]\n"
            "  [bold cyan]python train.py[/bold cyan]"
        )
        sys.exit(1)


def _ask(engine, question: str) -> str:
    beam   = int(os.getenv("BEAM_WIDTH", "4"))
    answer = engine.answer(question, beam_width=beam)
    if not answer.strip():
        answer = (
            "I'm not confident about that. Try rephrasing, or run more training epochs."
        )
    return answer


# ─────────────────────────────────────────────────────────────────────────────
# CLI commands
# ─────────────────────────────────────────────────────────────────────────────

@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    """India States LLM — fully offline Q&A from a custom-trained Transformer."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(chat)


@cli.command()
@click.argument("question", nargs=-1, required=True)
def ask(question):
    """Ask a single question and print the answer.

    \b
    Examples:
      python cli.py ask "Capital of Gujarat"
      python cli.py ask "Which is the largest state?"
      python cli.py ask "Population of Maharashtra"
    """
    q = " ".join(question)
    console.print(f"\n[bold yellow]Q:[/bold yellow] {q}")

    engine = _load_engine()
    with console.status("[green]Generating…[/green]", spinner="dots"):
        answer = _ask(engine, q)

    console.print(Panel(answer, title="[bold green]Answer[/bold green]",
                        border_style="green", padding=(1, 2)))


@cli.command()
def chat():
    """Interactive chat session with the trained LLM."""
    console.print(BANNER, style="bold cyan")

    console.print("[yellow]Loading model…[/yellow]")
    engine = _load_engine()
    console.print("[green]Model ready!\n[/green]")
    console.print("[dim]Commands: 'help' for examples, 'quit' to exit[/dim]\n")

    history = []

    while True:
        try:
            question = Prompt.ask("[bold cyan]You[/bold cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[yellow]Goodbye![/yellow]")
            break

        if not question:
            continue

        ql = question.lower()

        if ql in ("quit", "exit", "q", "bye"):
            console.print("[yellow]Goodbye![/yellow]")
            break

        if ql in ("help", "?", "examples"):
            print_help()
            continue

        if ql == "history":
            for i, (q, a) in enumerate(history[-5:], 1):
                console.print(f"  [dim]{i}.[/dim] [cyan]{q}[/cyan]")
            continue

        if ql in ("clear", "cls"):
            console.clear()
            console.print(BANNER, style="bold cyan")
            continue

        with console.status("[bold green]Thinking…[/bold green]", spinner="dots"):
            answer = _ask(engine, question)

        history.append((question, answer))
        console.print()
        console.print(Panel(
            answer,
            title="[bold green]Answer[/bold green]",
            border_style="green",
            padding=(0, 1),
        ))
        console.print()


@cli.command("list-states")
@click.option("--region", "-r", default=None, help="Filter by region (North/South/East/West/Central/Northeast)")
@click.option("--type",   "-t", "state_type", default=None, help="Filter by type (State / Union Territory)")
def list_states(region, state_type):
    """Show all states and union territories in a table."""
    try:
        from src.db_setup import get_connection, execute_query
        conn = get_connection()
    except Exception as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    sql    = "SELECT state_name, capital, area_sq_km, population, region, type FROM states WHERE 1=1"
    params = []
    if region:
        sql += " AND LOWER(region)=%s"
        params.append(region.lower())
    if state_type:
        sql += " AND type=%s"
        params.append(state_type)
    sql += " ORDER BY type, region, state_name"

    from src.db_setup import execute_query
    rows = execute_query(conn, sql, tuple(params))
    conn.close()

    t = Table(
        title="India — States and Union Territories",
        box=box.ROUNDED, header_style="bold magenta", show_lines=True,
    )
    t.add_column("#",            justify="right", style="dim")
    t.add_column("State / UT",  style="bold cyan")
    t.add_column("Capital",     style="green")
    t.add_column("Region",      style="yellow")
    t.add_column("Area (sqkm)", justify="right")
    t.add_column("Population",  justify="right")
    t.add_column("Type",        style="dim")

    for i, row in enumerate(rows, 1):
        t.add_row(
            str(i),
            row["state_name"], row["capital"], row["region"],
            f"{row['area_sq_km']:,}", f"{row['population']:,}", row["type"],
        )

    console.print(t)
    console.print(f"\n[dim]Total: {len(rows)} entries[/dim]")


@cli.command()
@click.argument("state_name")
def info(state_name):
    """Show complete details for one state.

    \b
    Example:
      python cli.py info Gujarat
      python cli.py info Kerala
    """
    try:
        from src.db_setup import get_connection, execute_query
        conn = get_connection()
        rows = execute_query(
            conn,
            "SELECT * FROM states WHERE LOWER(state_name) LIKE %s",
            (f"%{state_name.lower()}%",),
        )
        conn.close()
    except Exception as e:
        console.print(f"[red]{e}[/red]")
        sys.exit(1)

    if not rows:
        console.print(f"[red]No state found matching '{state_name}'[/red]")
        sys.exit(1)

    row = rows[0]
    lit = f"{row['literacy_rate']}%" if row.get("literacy_rate") else "N/A"

    info_table = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    info_table.add_column("Field", style="bold cyan", width=22)
    info_table.add_column("Value", style="white")

    info_table.add_row("Capital",       row["capital"])
    info_table.add_row("Region",        row["region"])
    info_table.add_row("Type",          row["type"])
    info_table.add_row("Area",          f"{row['area_sq_km']:,} sq km")
    info_table.add_row("Population",    f"{row['population']:,}")
    info_table.add_row("Largest City",  row.get("largest_city") or "N/A")
    info_table.add_row("Language(s)",   row.get("official_lang") or "N/A")
    info_table.add_row("Literacy Rate", lit)

    console.print(Panel(
        info_table,
        title=f"[bold cyan]{row['state_name']}[/bold cyan]",
        border_style="cyan", padding=(1, 2),
    ))


if __name__ == "__main__":
    cli()
