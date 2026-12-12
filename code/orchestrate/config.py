"""Path discovery and runtime configuration for the Orchestrate agent and evaluator."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def resolve_project_paths(
    dataset_dir: str | Path | None = None,
    output_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> tuple[Path, Path, Path, Path, Path]:
    """Resolve code root, workspace/repo root, dataset directory, and output CSV path.

    Supports both invocation from the repository root (`python code/main.py`)
    and clean-room invocation from an extracted zip root (`python main.py`).
    """
    code_root = Path(__file__).resolve().parent.parent
    cwd = Path.cwd().resolve()

    if dataset_dir is not None:
        ds = Path(dataset_dir).resolve()
        repo_root = ds.parent
    else:
        candidates = [
            cwd / "dataset",
            code_root / "dataset",
            code_root.parent / "dataset",
        ]
        ds = next((p.resolve() for p in candidates if p.is_dir()), (code_root.parent / "dataset").resolve())
        repo_root = ds.parent

    # Load optional .env from repo_root or code_root without overriding existing env vars.
    for env_candidate in (repo_root / ".env", code_root / ".env", cwd / ".env"):
        if env_candidate.is_file():
            load_dotenv(env_candidate, override=False)

    out = Path(output_path).resolve() if output_path is not None else (repo_root / "output.csv").resolve()
    cache = Path(cache_dir).resolve() if cache_dir is not None else (repo_root / ".orchestrate_cache").resolve()
    return code_root, repo_root, ds, out, cache


@dataclass(frozen=True)
class RuntimeConfig:
    """Configuration for model providers, determinism, caching, and tracing."""

    provider: str
    model: str
    vision_model: str
    judge_model: str
    temperature: float
    max_tokens: int
    cache_dir: Path
    traces_dir: Path
    requests_csv: Path
    dataset_dir: Path
    output_csv: Path
    evaluation_md: Path
    usage_report_md: Path

    @classmethod
    def from_env(
        cls,
        dataset_dir: str | Path | None = None,
        requests_csv: str | Path | None = None,
        output_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        provider: str | None = None,
        model: str | None = None,
        vision_model: str | None = None,
        judge_model: str | None = None,
    ) -> "RuntimeConfig":
        """Construct runtime configuration from CLI overrides and environment variables."""
        code_root, repo_root, ds_dir, out_csv, c_dir = resolve_project_paths(
            dataset_dir=dataset_dir,
            output_path=output_path,
            cache_dir=cache_dir,
        )

        selected_provider = (provider or os.environ.get("ORCHESTRATE_PROVIDER") or "").strip().lower()
        if not selected_provider:
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
                selected_provider = "gemini"
            elif os.environ.get("OPENAI_API_KEY"):
                selected_provider = "openai"
            elif os.environ.get("ANTHROPIC_API_KEY"):
                selected_provider = "anthropic"
            else:
                selected_provider = "unconfigured"

        default_models = {
            "gemini": "gemini-2.5-flash",
            "openai": "gpt-4.1-mini",
            "anthropic": "claude-sonnet-4-20250514",
            "mock": "mock-deterministic",
            "unconfigured": "unconfigured",
        }
        base_model = model or os.environ.get("ORCHESTRATE_MODEL") or default_models.get(selected_provider, "gemini-2.5-flash")
        v_model = vision_model or os.environ.get("ORCHESTRATE_VISION_MODEL") or base_model
        j_model = judge_model or os.environ.get("ORCHESTRATE_JUDGE_MODEL") or base_model

        req_path = Path(requests_csv).resolve() if requests_csv else (ds_dir / "marketing_requests.csv").resolve()
        eval_dir = (code_root / "evaluation").resolve()
        traces_dir = (eval_dir / "traces").resolve()

        return cls(
            provider=selected_provider,
            model=base_model,
            vision_model=v_model,
            judge_model=j_model,
            temperature=float(os.environ.get("ORCHESTRATE_TEMPERATURE", "0.0")),
            max_tokens=int(os.environ.get("ORCHESTRATE_MAX_TOKENS", "4096")),
            cache_dir=c_dir,
            traces_dir=traces_dir,
            requests_csv=req_path,
            dataset_dir=ds_dir,
            output_csv=out_csv,
            evaluation_md=(eval_dir / "evaluation.md").resolve(),
            usage_report_md=(eval_dir / "usage_report.md").resolve(),
        )
