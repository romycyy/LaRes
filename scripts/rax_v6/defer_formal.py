"""Keep the RAX freeze, but defer scoring across the three V6 sessions."""
from pathlib import Path
import sys


def apply(root):
    path = root / "services/agent_formal/checkpoint.py"
    source = path.read_text()
    marker = "        if supervisor.state.get('submission') and not config.agent_formal:"
    patch = """        if for_config(config).name == 'eureka_spin':
            summary['status'] = 'frozen_pending_all_sessions'
            summary['submission'] = supervisor.state.get('submission')
            return summary
"""
    if patch in source:
        return
    if source.count(marker) != 1:
        raise ValueError("Unexpected RAX checkpoint implementation")
    path.write_text(source.replace(marker, patch + marker))


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
