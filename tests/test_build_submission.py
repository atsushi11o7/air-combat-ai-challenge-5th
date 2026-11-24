from acac.tools.build_submission import find_unresolved_relative_imports


def write(root, relative, text=""):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_bundled_relative_imports_are_resolved(tmp_path):
    write(tmp_path, "__init__.py", "from .acac.policies.rule_based import Policy\n")
    write(tmp_path, "acac/__init__.py")
    write(tmp_path, "acac/agents/__init__.py")
    write(tmp_path, "acac/agents/agent.py")
    write(tmp_path, "acac/policies/__init__.py")
    write(tmp_path, "acac/policies/rule_based.py", "from ..agents.agent import Agent\n")
    assert find_unresolved_relative_imports(tmp_path) == []


def test_import_of_unbundled_module_is_reported(tmp_path):
    write(tmp_path, "__init__.py")
    write(tmp_path, "acac/__init__.py")
    write(tmp_path, "acac/policies/__init__.py")
    write(tmp_path, "acac/policies/neural.py", "from ..training.ppo import core\n")
    assert find_unresolved_relative_imports(tmp_path) == [
        "acac/policies/neural.py:1 (acac.training.ppo がない)"
    ]


def test_import_beyond_submission_root_is_reported(tmp_path):
    write(tmp_path, "__init__.py", "from .. import other\n")
    assert find_unresolved_relative_imports(tmp_path) == ["__init__.py:1 (提出物の外)"]
