"""Exercise the step that adds the patch head and the footnote to the review reports, in a scratch Git repository."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT  = Path(__file__).parents[1] / 'ai_review_finalize.py'
PATCH   = Path(__file__).parents[5] / '.agents' / 'skills' / 'review-mr' / 'patch.html'
REPORTS = ('ai-review.html', 'ai-review-low.html')


@pytest.fixture
def reports(tmp_path):
  subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
  for name in REPORTS:
    (tmp_path / name).write_text('<!doctype html>\n<html><head><title>%s</title></head>\n<body><p>Findings</p></body></html>\n' % name)
  return tmp_path


def finalize(cwd, *args, **env):
  base = {key: value for key, value in os.environ.items() if key not in ('CI_PIPELINE_ID', 'CI_JOB_ID')}
  proc = subprocess.run([sys.executable, str(SCRIPT), *args], cwd=cwd, check=True, stdout=subprocess.PIPE, text=True,
                        env=dict(base, **env))
  return proc.stdout


def footer(text):
  return text[text.index('<footer>'):text.index('</body>')]


def test_head_and_footnote_are_added_once(reports):
  out = finalize(reports, '--agent', 'Claude Code 2.1', '--model', 'opus', '--effort', 'high', '--mr', '9',
                 CI_PIPELINE_ID='123', CI_JOB_ID='456')
  assert out.count('FINALIZED=') == 2
  patch = PATCH.read_text()
  for name in REPORTS:
    text = (reports / name).read_text()
    assert text.index(patch) < text.index('</head>')
    assert text.index('<p>Findings</p>') < text.index('<footer>')
    for value in ('Agent: Claude Code 2.1', 'Model: opus', 'Effort: high', 'MR: !9', 'CI pipeline: 123', 'CI job: 456'):
      assert value in footer(text)
  finished = [(reports / name).read_text() for name in REPORTS]
  assert finalize(reports).count('UNCHANGED=') == 2
  assert finished == [(reports / name).read_text() for name in REPORTS]


def test_empty_values_are_omitted_and_values_are_escaped(reports):
  finalize(reports, '--agent', 'opencode <1.2>', '--effort', '')
  text = footer((reports / 'ai-review.html').read_text())
  assert 'Agent: opencode &lt;1.2&gt;' in text and 'Date: ' in text
  for name in ('Model', 'Effort', 'MR', 'CI pipeline', 'CI job'):
    assert name + ':' not in text
