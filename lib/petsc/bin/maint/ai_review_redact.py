#!/usr/bin/env python3
"""
Copy standard input to standard output with secrets replaced by [REDACTED].

  opencode run ... 2> >(python3 lib/petsc/bin/maint/ai_review_redact.py > LOG)

A secret is a value of 8 or more characters in an environment variable whose
name contains TOKEN, KEY, SECRET, PASS, _PWD, HEADERS, JWT, or AUTH, or the
credential after an Authorization or API key name, or after Bearer. The script
works on bytes, so no input can make it fail and stop the program that writes
to it.
"""
import os
import re
import sys

NAME_RE  = re.compile(r'TOKEN|KEY|SECRET|PASS|_PWD|HEADERS|JWT|AUTH', re.IGNORECASE)
CRED_RE  = re.compile(rb'''((?:authorization|api[-_]?key)["']?\s*[:=]\s*["']?(?:(?:bearer|basic)\s+)?|bearer\s+)[^\s"',;}]+''', re.IGNORECASE)
REDACTED = b'[REDACTED]'

def redact(line, secrets):
  """Return line with each secret and each credential replaced."""
  for secret in secrets: line = line.replace(secret, REDACTED)
  return CRED_RE.sub(rb'\1' + REDACTED, line)

def main():
  # GitLab masks only values of 8 or more characters. A longer value can contain a shorter one, so it goes first.
  secrets = sorted({os.fsencode(value) for name, value in os.environ.items() if NAME_RE.search(name) and len(value) >= 8}, key=len, reverse=True)
  for line in sys.stdin.buffer:
    sys.stdout.buffer.write(redact(line, secrets))
    sys.stdout.buffer.flush()

if __name__ == '__main__':
  main()
