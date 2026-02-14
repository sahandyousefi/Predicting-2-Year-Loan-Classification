import re
import shlex
from pathlib import Path

import yaml

from credit_risk.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]


def _compose() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())


def _stages() -> set[str]:
    text = (ROOT / "Dockerfile").read_text()
    return set(re.findall(r"^FROM\s+\S+\s+AS\s+(\w+)", text, flags=re.MULTILINE))


def test_compose_targets_exist_in_dockerfile():
    services = _compose()["services"]
    targets = {s["build"]["target"] for s in services.values() if "build" in s}
    assert targets <= _stages()
    assert {"api", "app"} <= targets


def test_services_share_the_model_volume_and_wait_for_training():
    compose = _compose()
    services = compose["services"]
    assert "artifacts" in compose["volumes"]
    assert "artifacts:/app/artifacts" in services["train"]["volumes"]
    for name in ("api", "app"):
        assert "artifacts:/app/artifacts:ro" in services[name]["volumes"]
        condition = services[name]["depends_on"]["train"]["condition"]
        assert condition == "service_completed_successfully"


def test_train_command_uses_existing_cli_subcommands():
    script = _compose()["services"]["train"]["command"][-1]
    used = {
        tokens[1]
        for line in script.splitlines()
        if (tokens := shlex.split(line.replace("$$", "$")))
        and tokens[0] == "credit-risk"
    }
    available = set(build_parser()._subparsers._group_actions[0].choices)
    assert used == {"synthesize", "train"}
    assert used <= available


def test_app_defaults_to_the_offline_provider():
    env = _compose()["services"]["app"]["environment"]
    assert "LLM_PROVIDER=${LLM_PROVIDER:-mock}" in env
    assert not any(item.startswith("LLM_API_KEY=") for item in env)


def test_app_stage_copies_the_streamlit_entry_point():
    text = (ROOT / "Dockerfile").read_text()
    app_stage = text.split("AS app", 1)[1].split("FROM", 1)[0]
    assert "COPY app ./app" in app_stage
    assert "app/streamlit_app.py" in app_stage
