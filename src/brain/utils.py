from rich.console import Console
from pathlib import Path

console = Console()
print = console.print


def find_project_root(indicator="toml") -> Path:
    """
    Find project root for relative paths
    """
    root_indicators = {
        "toml": "pyproject.toml",
        "git": ".git",
        "venv": ".venv",
    }
    # select indicator, use pyproject.toml as default
    indicator_path = root_indicators.get(indicator, "pyproject.toml")

    run_dir = Path.cwd()

    current_dir = run_dir
    while current_dir != current_dir.parent:
        if (current_dir / indicator_path).exists():
            break
        current_dir = current_dir.parent
    if current_dir != Path("/"):
        return current_dir
    else:
        print("Project root not found!")
        print(f"Set [cwd = {run_dir}] as project root")
        return run_dir
