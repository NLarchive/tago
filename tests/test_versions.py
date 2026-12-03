"""One version everywhere: package, pyproject, prompt and the latest CHANGELOG entry must agree."""
import re
from pathlib import Path

import tago
from tago.config import PROMPT_VERSION

ROOT = Path(__file__).resolve().parents[1]


def _latest_release():
    text = (ROOT / 'CHANGELOG.md').read_text(encoding='utf-8')
    m = re.search(r'^## (\d+\.\d+\.\d+) \(prompt `(v\d+\.\d+)`\)', text, re.M)
    assert m, 'CHANGELOG.md has no "## x.y.z (prompt `vNN.N`)" heading'
    return m.group(1), m.group(2)


def test_pyproject_matches_package():
    pyproject = (ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    assert re.search(r'^version = "%s"$' % re.escape(tago.__version__), pyproject, re.M)


def test_latest_changelog_entry_matches_code():
    version, prompt = _latest_release()
    assert version == tago.__version__
    assert prompt == PROMPT_VERSION


def test_no_stray_colab_labels_in_notebooks_dir():
    names = [p.name for p in (ROOT / 'notebooks').glob('*.ipynb')]
    assert names == ['tago_v38_t4-agent_graph_orchestration.ipynb'], names
