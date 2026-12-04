"""Exercise the commits file and the temporary CI commit detection in a scratch Git repository, without glab or the network."""
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).parents[1] / 'ai_review_fetch.py'
SPEC = importlib.util.spec_from_file_location('ai_review_fetch', SCRIPT)
fetch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch)

TEMP_SUBJECT = fetch.TEMP_CI_SUBJECT + ' Runs only jobs: linux-gcc'


def git(repo, *args):
  return subprocess.run(['git', '-C', str(repo), *args], check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def commit(repo, subject, files):
  for name, text in files.items():
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
  git(repo, 'add', '--', *files)
  git(repo, 'commit', '-q', '-m', subject)
  return git(repo, 'rev-parse', 'HEAD')


@pytest.fixture
def repo(tmp_path):
  git(tmp_path, 'init', '-q', '-b', 'main')
  git(tmp_path, 'config', 'user.name', 'Test')
  git(tmp_path, 'config', 'user.email', 'test@example.com')
  git(tmp_path, 'config', 'commit.gpgsign', 'false')
  base = commit(tmp_path, 'Base', {'a.c': 'a\n', 'b.c': 'b\n', 'output/ex1.out': 'x\n', '.gitlab-ci.yml': 'stages: []\n'})
  git(tmp_path, 'update-ref', 'refs/remotes/origin/main', base)
  git(tmp_path, 'update-ref', 'refs/remotes/origin/release', base)
  git(tmp_path, 'checkout', '-q', '-b', 'feature')
  return tmp_path


def run_branch(repo):
  proc = subprocess.run([sys.executable, str(SCRIPT), 'branch'], cwd=repo, check=True, stdout=subprocess.PIPE, text=True)
  return dict(line.split('=', 1) for line in proc.stdout.splitlines())


def test_one_commit_has_no_patches(repo):
  path = 'src/snes/tutorials/output/' + 'x' * 60 + '.out'
  commit(repo, 'Change a', {'a.c': 'a2\n', path: 'y\n'})
  out = run_branch(repo)
  assert out['COMMITS'] == '1'
  text = Path(out['COMMITS_FILE']).read_bytes()
  assert b'Change a' in text and b'a.c' in text and path.encode() in text
  assert fetch.SHARED_HEADER not in text
  assert b'diff --git' not in text


def test_patches_of_files_that_several_commits_change(repo):
  commit(repo, 'Change a and ex1.out', {'a.c': 'a2\n', 'output/ex1.out': 'y\n'})
  commit(repo, 'Change a, b, and ex1.out', {'a.c': 'a3\n', 'b.c': 'b2\n', 'output/ex1.out': 'z\n'})
  out = run_branch(repo)
  assert out['COMMITS'] == '2'
  listing, shared = Path(out['COMMITS_FILE']).read_bytes().split(fetch.SHARED_HEADER)
  assert b'output/ex1.out' in listing and b'b.c' in listing
  assert shared.count(b'diff --git a/a.c b/a.c') == 2
  assert b'diff --git a/b.c' not in shared and b'diff --git a/output/ex1.out' not in shared
  assert shared.index(b'+a2') < shared.index(b'+a3')


def test_patches_above_the_limit_are_omitted(repo, monkeypatch):
  commit(repo, 'Change a and b', {'a.c': 'a2\n', 'b.c': 'b2\n'})
  commit(repo, 'Change a and b again', {'a.c': 'a3\n', 'b.c': 'b3\n'})
  monkeypatch.setattr(fetch, 'SHARED_LIMIT', 1)
  monkeypatch.chdir(repo)
  count, text = fetch.commit_log('main..feature', fetch.DEFAULT_TIMEOUT)
  shared = text.split(fetch.SHARED_HEADER)[1]
  assert count == 2
  assert b'diff --git' not in shared
  assert b'git log -p --reverse main..feature -- PATH' in shared and shared.endswith(b'\na.c\nb.c\n')


def test_temporary_ci_commit_needs_subject_and_header(repo, monkeypatch):
  commit(repo, 'Change a', {'a.c': 'a2\n'})
  commit(repo, TEMP_SUBJECT, {'.gitlab-ci.yml': 'stages: [one]\n'})
  temp = commit(repo, TEMP_SUBJECT, {'.gitlab-ci.yml': fetch.TEMP_CI_HEADER.decode() + '# runjobs.py\nstages: [two]\n'})
  monkeypatch.chdir(repo)
  assert fetch.temp_ci_commits('main..feature', fetch.DEFAULT_TIMEOUT) == ['%s %s' % (temp, TEMP_SUBJECT)]


def test_local_merge_request_commits_need_no_fetch(repo, monkeypatch):
  commit(repo, 'Change a', {'a.c': 'a2\n'})
  head = commit(repo, 'Change b', {'b.c': 'b2\n'})
  calls = []
  run = fetch.run
  monkeypatch.setattr(fetch, 'run', lambda cmd, *args, **kwargs: calls.append(cmd) or run(cmd, *args, **kwargs))
  monkeypatch.chdir(repo)
  count, text, temp = fetch.mr_commits('7', git(repo, 'rev-parse', 'main'), head, fetch.DEFAULT_TIMEOUT)
  assert (count, temp) == (2, [])
  assert b'Change a' in text and b'Change b' in text
  assert not any('fetch' in cmd for cmd in calls)


def test_unavailable_merge_request_commits_fall_back_to_messages(repo, monkeypatch, capsys):
  newest_first = [{'id': 'c' * 40, 'title': TEMP_SUBJECT, 'message': TEMP_SUBJECT + '\n', 'author_name': 'B',
                   'author_email': 'b@example.com', 'authored_date': '2026-12-02'},
                  {'id': 'd' * 40, 'title': 'Change a', 'message': 'Change a\n\n- detail\n', 'author_name': 'A',
                   'author_email': 'a@example.com', 'authored_date': '2026-12-01'}]
  monkeypatch.setattr(fetch, 'glab_json', lambda path, timeout: newest_first)
  monkeypatch.chdir(repo)
  count, text, temp = fetch.mr_commits('7', 'e' * 40, 'f' * 40, fetch.DEFAULT_TIMEOUT)
  assert count == 2
  assert text.index(b'Change a') < text.index(TEMP_SUBJECT.encode())
  assert b'    - detail' in text
  assert temp == ['%s %s' % ('c' * 40, TEMP_SUBJECT)]
  warnings = capsys.readouterr().out
  assert 'per-commit structure is not covered' in warnings and 'subject only' in warnings


def test_shallow_clone_falls_back_to_messages(repo, tmp_path_factory, monkeypatch, capsys):
  commit(repo, 'Change a', {'a.c': 'a2\n'})
  head = commit(repo, 'Change b', {'b.c': 'b2\n'})
  git(repo, 'update-ref', 'refs/merge-requests/7/head', head)
  clone = tmp_path_factory.mktemp('shallow')
  git(clone, 'clone', '-q', '--depth', '1', '--no-single-branch', repo.as_uri(), '.')
  monkeypatch.setattr(fetch, 'glab_json', lambda path, timeout: [{'id': head, 'title': 'Change b', 'message': 'Change b\n'}])
  monkeypatch.chdir(clone)
  count, text, temp = fetch.mr_commits('7', git(repo, 'rev-parse', 'main'), head, fetch.DEFAULT_TIMEOUT)
  assert count == 1 and b'Change b' in text
  assert 'shallow clone' in capsys.readouterr().out
