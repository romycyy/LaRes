"""Validate operator configs and preview the agent-facing workspace without starting a model."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from harness.codex_cli.auto_research import populate_workspace
from services.controller.frontend import load_configuration
from services.mcp_contract import Contract
from services.workspace.validate import validate

configs = [load_configuration(p) for p in Path("runtime/auto-research").glob("*/operator-input.json")]
assert len(configs) == 3
assert sorted(s for c in configs for s in c.exploration_seeds) == list(range(7300, 7396))
for config in configs:
    contract = Contract.from_config(config)
    assert contract.robot_names == {"eureka_status", "eureka_step", "eureka_observe"}
    assert not contract.external_perception
    assert config.agent_cli == "claude" and config.agent_effort == "xhigh"
    with TemporaryDirectory(dir=config.root) as folder:
        workspace = Path(folder)
        populate_workspace(config, workspace)
        assert not list((workspace / "code").iterdir())
        assert not list((workspace / "memory").iterdir())
        assert not (workspace / "runtime/experts").exists()
        assert "211" in (workspace / "TASK.md").read_text()
        errors = validate(workspace, tools=contract.tool_names, cli="claude", benchmark="eureka_spin")
        if errors:
            raise ValueError(json.dumps(errors[:15]))
        print(config.exploration_seeds[0], "workspace verified")
