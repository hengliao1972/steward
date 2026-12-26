"""RSI controller policy shared by interactive episodes and reproducible RSI runs."""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile

_catalog_path = Path(__file__).with_name("rsi_models.json")
if not _catalog_path.is_file():
    _catalog_path = Path(__file__).resolve().parents[2] / "dsh/packages/dsh-bundle-rsi/models.json"
_catalog = json.loads(_catalog_path.read_text(encoding="utf-8"))
DEFAULT_MODEL = _catalog["default"]
DEFAULT_MAX_MODEL_CALLS = _catalog["defaultMaxModelCalls"]
RESPONSES_MODELS = tuple(_catalog["responses"])
DEEPSEEK_MODELS = tuple(_catalog["deepseek"])
GEMINI_MODELS = tuple(_catalog["gemini"])
DEFAULT_EFFORTS = _catalog["defaultEfforts"]
CHAT_MODELS = {model: tuple(efforts) for model, efforts in
               (_catalog["responses"] | _catalog["chatCompletions"] | _catalog["deepseek"] | _catalog["gemini"]).items()}

BASE_POLICY = (
    "你是 RSI。用 Observe 确认目标，参考经验将本体动作编成工作块，用 Plan 检查并用 Execute 执行。"
    "根据新的观测检查结果，必要时用 Explore 调整策略或 Reflect 对照执行反馈并记入 Memory。"
    "最后用 Exit 简要说明完成依据或放弃原因。"
)


def controller_name(value):
    """Accept the previous native controller id at command and HTTP entry points."""
    return "rsi" if value == "doro-bot" else value


def settings_with_aliases(settings: Mapping[str, str]) -> dict[str, str]:
    """Use RSI settings when both names are supplied in one environment."""
    aliases = {"RSI_" + key[5:]: value for key, value in settings.items() if key.startswith("DORO_")}
    return aliases | dict(settings)


def task_outcome(memory: Path) -> dict:
    """Read the terminal decision from the task trajectory after its writer exits."""
    with memory.open(encoding="utf-8") as stream:
        last = deque(stream, maxlen=1)
    row = json.loads(last[0]) if last else {}
    if (not isinstance(row, dict) or row.get("type") != "exit" or row.get("reason") not in ("completed", "gave_up", "model_call_limit")
            or not isinstance(row.get("summary"), str) or type(row.get("modelCalls")) is not int or row["modelCalls"] < 1):
        raise ValueError("RSI trajectory has no terminal decision")
    return {"reason": row["reason"], "summary": row["summary"], "modelCalls": row["modelCalls"],
            "memoryFile": str(memory)}


@dataclass(frozen=True)
class RSIExperience:
    """Published revisions are immutable. An explicit file pins a controller to that source."""

    path: Path | None
    revision: int | None

    def text(self) -> str:
        return self.path.read_text(encoding="utf-8") if self.path is not None else ""

    def source(self) -> dict:
        return {"file": self.path.name if self.path else None, "revision": self.revision}


def _experience_files(home: Path, pattern: str):
    """Read earlier releases in place. New files take precedence on a name collision."""
    roots = [home / "doro-experience", home / "rsi-experience"]
    if home.name == "rsi" and (home.parent / "doro-bot/profiles/doro/package.json").is_file():
        roots.insert(0, home.parent / "doro-bot/doro-experience")
    return {file.name: file for root in roots for file in root.glob(pattern)}.values()


def experience_revisions(home: Path) -> list[RSIExperience]:
    """List published Verifier revisions in descending numeric order."""
    revisions = [(int(p.stem[1:]), p) for p in _experience_files(home, "v*.txt")
                 if p.stem[1:].isascii() and p.stem[1:].isdigit() and p.is_file()]
    return [RSIExperience(path, version) for version, path in sorted(revisions, reverse=True)]


def published_experience(home: Path) -> RSIExperience:
    """Read the latest complete Verifier publication in this RSI home."""
    return next(iter(experience_revisions(home)), RSIExperience(None, 0))


def experience_options(home: Path) -> dict[str, RSIExperience]:
    """Resolve the latest saved iteration and list the sources a task can pin."""
    revisions = experience_revisions(home)
    latest = revisions[0] if revisions else RSIExperience(None, 0)
    choices = {rev.path.stem: rev for rev in revisions}
    candidates = []
    for path in _experience_files(home, "candidates/*.txt"):
        try:
            entry = path.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISREG(entry.st_mode) and entry.st_size:
            candidates.append((entry.st_mtime_ns, path))
    candidates.sort(reverse=True)
    for _, path in candidates:
        choices["candidate/" + path.name] = RSIExperience(path, None)
    if candidates and (latest.path is None or candidates[0][0] > latest.path.stat().st_mtime_ns):
        latest = choices["candidate/" + candidates[0][1].name]
    return {"default": latest, **choices}


def publish_experience(home: Path, previous: int, text: str) -> RSIExperience:
    """Publish a complete revision only if another Verifier has not claimed the next version."""
    path = home / "rsi-experience" / f"v{previous + 1}.txt"
    if any(item.revision == previous + 1 for item in experience_revisions(home)):
        raise FileExistsError(path)
    _write_experience(path, text)
    return RSIExperience(path, previous + 1)


def register_candidate(home: Path, source: Path) -> Path:
    """Make a completed review or RSI round's experience selectable in its RSI home."""
    path = home / "rsi-experience/candidates" / (source.parent.name + ".txt")
    _write_experience(path, source.read_text(encoding="utf-8"))
    return path


def _write_experience(path: Path, text: str) -> None:
    if not text.strip():
        raise ValueError("Verifier experience is empty")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
    try:
        staging.write_text(text, encoding="utf-8")
        os.link(staging, path)
    finally:
        staging.unlink(missing_ok=True)


@dataclass(frozen=True)
class RSITask:
    """The current instruction and the two files selected at task admission."""

    memory: Path
    instruction: str
    experience: RSIExperience
    max_model_calls: int = DEFAULT_MAX_MODEL_CALLS
    experience_text: str = ""

    def memory_page(self, task_id: str, after: int) -> dict:
        """Page by byte position, withholding an unfinished JSONL row until its newline arrives."""
        start = after if self.memory.stem == task_id else 0
        rows = []
        try:
            stream = self.memory.open("rb")
        except FileNotFoundError:
            start = end = 0
        else:
            with stream:
                if start:
                    stream.seek(start - 1)
                    if stream.read(1) != b"\n":
                        start = 0
                stream.seek(start)
                end = start
                while len(rows) < 32 and end - start < 128 * 1024:
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        break
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict) or not isinstance(row.get("type"), str):
                            raise ValueError("invalid Memory row")
                        rows.append(row)
                    except (ValueError, UnicodeError):
                        rows.append({"type": "read_error", "offset": end})
                    end = stream.tell()
        return {"id": self.memory.stem, "file": self.memory.name, "instruction": self.instruction,
                "experience": self.experience.source(), "start": start, "next": end, "entries": rows}


def chat_models(default: str) -> dict[str, tuple[str, ...]]:
    """Include the deployment's default model even when it has no console preset."""
    return CHAT_MODELS if default in CHAT_MODELS else CHAT_MODELS | {default: ()}


def model_provider(model: str) -> str:
    """Return the RSI profile provider that serves the selected model."""
    if model in DEEPSEEK_MODELS:
        return "deepseek-official"
    if model in GEMINI_MODELS:
        return "google"
    return "rsi-openai-responses" if model in RESPONSES_MODELS else "openai"


def api_key_env(model: str, settings: Mapping[str, str]) -> str:
    """Select credentials for this model, honoring Google's key precedence."""
    if model in DEEPSEEK_MODELS:
        return "DEEPSEEK_API_KEY"
    if model in GEMINI_MODELS:
        return "GOOGLE_API_KEY" if settings.get("GOOGLE_API_KEY") else "GEMINI_API_KEY"
    return "OPENAI_API_KEY"


def read_policy(path: Path | None) -> str:
    """Read the plain-text policy once at launch so all turns in an episode use one version."""
    if path is None:
        return BASE_POLICY
    policy = path.read_text(encoding="utf-8").strip()
    if not policy:
        raise ValueError(f"empty RSI policy: {path}")
    return policy
