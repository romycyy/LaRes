"""Apply this overlay to a fresh, pinned RAX container-branch checkout."""
from pathlib import Path
import shutil
import sys

root = Path(sys.argv[1])
here = Path(__file__).resolve().parent
registry = root / "services/benchmarks.py"
entry = """    'eureka_spin': Benchmark(
        name='eureka_spin', label='RAX on Eureka, state-observation adaptation',
        adapter='services.eureka_spin.benchmark',
        robot_tools=frozenset({'eureka_status', 'eureka_observe', 'eureka_step'}),
        geometry_tools=frozenset(), unscoped_tools=frozenset(), mutating=frozenset({'eureka_step'}),
        previewable=frozenset(), status_tool='eureka_status', observe_tool='eureka_observe',
        tool_prefixes=('eureka_',), episode_tool_prefixes=('eureka_',),
        simulator_modules=('services.eureka_spin.server',), startup_seconds=180,
        robot={'benchmark': 'Eureka', 'status': 'eureka_status', 'observe': 'eureka_observe',
               'step': 'eureka_step', 'plan': '', 'pixel': '', 'hz': 60, 'cameras': (),
               'overview_camera': '', 'overview': 'state vector', 'wrist_images': '', 'arms': 'single',
               'tracking_skill': 'robot-interface'},
        graded_score=False, wall_limit=False, episode_reviews=False, method_skills=False,
        planner_files=('services/eureka_spin/server.py', 'services/eureka_spin/backend.py'),
        vocabulary=r'eureka_', task_tag='Eureka', score_label='Sustained success',
        layout_note='32 reserved exploration layouts and 256 held-out cases.',
        setup_defaults={'formal_episodes': 256, 'formal_workers': 1, 'formal_eval_seed': 1,
                        'exploration_start_seed': 7300, 'demonstration_context': 'none',
                        'expert_demonstrations': 0, 'observation_profile': 'state'},
        cli_defaults={'formal_episodes': 256, 'formal_workers': 1, 'exploration_start_seed': 7300},
        fixed={'expert_demonstrations': (0, 'State-only adaptation'),
               'demonstration_context': ('none', 'State-only adaptation'),
               'external_perception': ('off', 'State-only adaptation')},
    ),
"""
marker = "BENCHMARKS = {\n"
source = registry.read_text()
if source.count(marker) != 1 or "'eureka_spin': Benchmark" in source:
    raise ValueError("Expected the fresh pinned registry")
registry.write_text(source.replace(marker, marker + entry))
contract = root / "services/mcp_contract.py"
contract.write_text(contract.read_text().replace("PROFILES = ('rgbd', 'rgb-only')",
                                                 "PROFILES = ('rgbd', 'rgb-only', 'state')"))
config = root / "services/controller/config.py"
config.write_text(config.read_text().replace("MAX_FORMAL_EPISODES = 150", "MAX_FORMAL_EPISODES = 256"))
shutil.copytree(here / "services/eureka_spin", root / "services/eureka_spin")
shutil.copyfile(here.parents[1] / "lares/envs/eureka_pen_spin/layout.py",
                root / "services/eureka_spin/layout.py")
import defer_formal
defer_formal.apply(root)
cli = root / "scripts/configure_auto_research.py"
cli.write_text(cli.read_text().replace("choices=('rgbd', 'rgb-only')", "choices=('rgbd', 'rgb-only', 'state')"))
setup = root / "services/workspace/setup.py"
setup.write_text(setup.read_text().replace("'perception': 'depth' if", "'perception': 'state' if self.contract.observation_profile == 'state' else 'depth' if"))
description = root / "services/workspace/contract_files.py"
description.write_text(description.read_text().replace("    if contract.observation.geometry:",
    "    if contract.observation_profile == 'state':\n"
    "        geometry = 'Use the 211 state values in TASK.md. The robot service supplies no images.'\n"
    "    elif contract.observation.geometry:"))
recipe = root / "services/workspace/recipes.py"
recipe.write_text(recipe.read_text().replace("COMMON_OMISSIONS = (", "COMMON_OMISSIONS = (\n"
    "    SkillRule('gemini', lambda s: not s.contract.external_perception),"))
agents = root / "auto_research_agent/AGENTS.md"
agents.write_text(agents.read_text().replace("Use\n   [gemini](.agents/skills/gemini/SKILL.md) for visual and spatial perception.",
    "{% if observation_profile != 'state' %}\n   Use [gemini](.agents/skills/gemini/SKILL.md) for visual and spatial perception.\n{% endif %}"))
shutil.copytree(here / "agent_skills", root / "agent_skills", dirs_exist_ok=True)
instructions = agents.read_text()
instructions = instructions.replace("Each rehearsal uses one exploration episode. Gemini spending is capped for the whole\ntask, the formal batch included; see the gemini skill.",
    "Each rehearsal uses one exploration episode.\n{% if observation_profile != 'state' %}\n"
    "Gemini spending is capped for the whole task, the formal batch included; see the gemini skill.\n{% endif %}")
agents.write_text(instructions)
control = root / "agent_skills/auto-research/autonomous-control/SKILL.md"
text = control.read_text()
text = text.replace("- Use Gemini when simple perception rules are insufficient. Write your own\n"
                    "  prompts and response-processing code; see the [gemini skill](../gemini/SKILL.md).",
                    "{% if observation_profile != 'state' %}\n- Use Gemini when needed. See the [gemini skill](../gemini/SKILL.md).\n{% endif %}")
text = text.replace('    # ctx.call("dexjoco_step", actions=action_rows)  # official rows: flange xyz, rotvec, hand joints\n'
                    '    # ctx.call("dexjoco_hold", steps=10)', '    # ctx.call("{{ robot.step }}", actions=action_rows)')
control.write_text(text)
