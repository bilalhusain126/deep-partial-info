"""
Test of the quick start of the README at a tiny budget.
"""

import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TINY_BUDGET = {'steps=2000': 'steps=20', 'num_paths=2000': 'num_paths=200', 'global_iterations=5': 'global_iterations=2',
               'simulate_paths(5000)': 'simulate_paths(500)'}


def quick_start_code() -> str:
    """Return the code of the quick start, from README.md or, in the development repository, release/README.md."""
    for path in (ROOT / 'README.md', ROOT / 'release' / 'README.md'):
        text = path.read_text() if path.exists() else ''
        match = re.search(r'## Quick start.*?```python\n(.*?)```', text, re.DOTALL)
        if match:
            return match.group(1)
    raise FileNotFoundError('no README with a quick start')


def test_quick_start():
    """Run the quick start at a tiny budget and check that the errors are finite."""
    code = quick_start_code()
    for budget, tiny in TINY_BUDGET.items():
        assert budget in code, budget
        code = code.replace(budget, tiny)
    namespace = {}
    exec(code, namespace)
    result = namespace['result']
    assert math.isfinite(result['err_nu']) and math.isfinite(result['value_gap'])


if __name__ == '__main__':
    test_quick_start()
    print('quick start: passed')
