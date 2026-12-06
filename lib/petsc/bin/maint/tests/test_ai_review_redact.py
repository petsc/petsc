"""Check that the stderr filter of the opencode CI job redacts secrets."""
from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).parents[1] / 'ai_review_redact.py'


def test_redacts_secrets():
  env  = {'FAKE_TOKEN': 'tok-12345678', 'OTLP_HEADERS': 'Authorization=Basic tok-12345678', 'DB_PASS': 'pass-12345678',
          'MYSQL_PWD': 'pwd-12345678', 'SHORT_KEY': 'abc', 'PLAIN': 'visible-12345678', 'PWD': '/build/dir-12345678'}
  data = (b'env Authorization=Basic tok-12345678\n'
          b'value tok-12345678, pass-12345678, pwd-12345678, short abc, plain visible-12345678 /build/dir-12345678\n'
          b'{"Authorization": "Bearer sk.abc_DEF"} x-api-key: k-9 apiKey=k-10 -H Bearer zz.yy\n'
          b'bytes \xff\xfe\n')
  out  = subprocess.run([sys.executable, str(SCRIPT)], input=data, env=env, check=True, stdout=subprocess.PIPE).stdout
  assert out == (b'env [REDACTED]\n'
                 b'value [REDACTED], [REDACTED], [REDACTED], short abc, plain visible-12345678 /build/dir-12345678\n'
                 b'{"Authorization": "Bearer [REDACTED]"} x-api-key: [REDACTED] apiKey=[REDACTED] -H Bearer [REDACTED]\n'
                 b'bytes \xff\xfe\n')
