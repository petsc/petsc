#!/usr/bin/env python3
"""
Finish the reports that the review-mr and review-mr-post skills in .agents/skills/ write.

  ai_review_finalize.py [--agent NAME] [--model NAME] [--effort LEVEL] [--mr IID]

In ai-review.html and ai-review-low.html in the repository root, insert the
patch styling and script of .agents/skills/review-mr/patch.html before
</head>, and add a footnote before </body>. The footnote gives the agent,
model, effort level, current date and time, merge request IID, and the
CI_PIPELINE_ID and CI_JOB_ID environment variables, omitting empty values.
This script adds these parts so that the model does not write them into both
reports. A report this script already finished is left unchanged.

For each report, the script prints FINALIZED=PATH or UNCHANGED=PATH.
Both reports are read and checked before either is changed.
Exit status: 0 success, 1 failure.
"""
import os
import re
import sys
import html
import argparse
import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ai_review_fetch import DEFAULT_TIMEOUT, EXIT_OK, IID_RE, chdir_root, die, emit  # noqa: E402

REPORTS = ('ai-review.html', 'ai-review-low.html')
PATCH   = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', '..', '.agents', 'skills', 'review-mr', 'patch.html')
MARKER  = '<!-- finished by ai_review_finalize.py -->\n'
HEAD_RE = re.compile(r'</head\s*>', re.IGNORECASE)
BODY_RE = re.compile(r'</body\s*>', re.IGNORECASE)

def read(path):
  try:
    with open(path, encoding='utf-8') as fd: return fd.read()
  except OSError as exc:
    die('cannot read %s: %s' % (path, exc))

def footnote(args):
  now   = datetime.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M %Z')
  items = (('Agent', args.agent), ('Model', args.model), ('Effort', args.effort), ('Date', now),
           ('MR', args.mr and '!' + args.mr), ('CI pipeline', os.environ.get('CI_PIPELINE_ID')),
           ('CI job', os.environ.get('CI_JOB_ID')))
  text  = ' | '.join('%s: %s' % (name, html.escape(value)) for name, value in items if value)
  return '<footer><hr><p><small>%s</small></p></footer>\n' % text

def finish(text, path, head, foot):
  """Return text with the patch head and the footnote added."""
  match = HEAD_RE.search(text)
  if not match: die('%s has no </head>; write each report as a complete HTML document' % path)
  text  = text[:match.start()] + MARKER + head + text[match.start():]
  ends  = list(BODY_RE.finditer(text))
  at    = ends[-1].start() if ends else len(text)
  return text[:at] + foot + text[at:]

def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--agent', default='', help='agent and version that performed the review')
  parser.add_argument('--model', default='', help='model that performed the review')
  parser.add_argument('--effort', default='', help='effort level, when the agent reports one')
  parser.add_argument('--mr', default='', help='merge request IID')
  args = parser.parse_args()
  if args.mr and not IID_RE.match(args.mr): die('invalid merge request IID %r' % args.mr)
  chdir_root(DEFAULT_TIMEOUT)

  head    = read(PATCH)
  foot    = footnote(args)
  reports = [(path, read(path)) for path in REPORTS]
  done    = [(path, text if MARKER in text else finish(text, path, head, foot), MARKER in text) for path, text in reports]
  for path, text, unchanged in done:
    if unchanged: continue
    try:
      with open(path, 'w', encoding='utf-8') as fd: fd.write(text)
    except OSError as exc:
      die('cannot write %s: %s' % (path, exc))
  for path, _, unchanged in done: emit('UNCHANGED' if unchanged else 'FINALIZED', os.path.abspath(path))
  return EXIT_OK

if __name__ == '__main__':
  sys.exit(main())
