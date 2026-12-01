#!/usr/bin/env python3
#
#    Generates etag and ctag (use -noctags to skip generation of ctags) files for PETSc
#    Adds file names to list of tags in a TAGS file
#    Also removes the #define somefunction_ somefunction from the tags list
#
#
#
#   Walks through the PETSc tree generating the TAGS file
#
import os
import shlex
import sys
import subprocess

def addFileNameTags(filename):
  removedefines = 0
  f = open(filename, 'rb')
  g = open('TAGS', 'wb')
  line = f.readline()
  while line:
    if not (removedefines and line.startswith(b'#define ')): g.write(line)
    if line.startswith(b'\f'):
      line = f.readline()
      g.write(line)
      line = line[0:line.index(b',')]
      if os.path.dirname(line).endswith(b'custom') and not line.endswith(b'.h'):
        removedefines = 1
      else: removedefines = 0
      line = os.path.basename(line)
      g.write(line + b':\x7f' + line + b'\x01,1\n')
    line = f.readline()
  f.close()
  g.close()
  return

def createTags(flist,ctagscmd,etagfile,ctagfile):
  # call etags and ctags on blocks of 1000 files to keep the command lines short
  for i in range(0, len(flist), 1000):
    createTagsBlock(flist[i:i+1000],ctagscmd,etagfile,ctagfile)
  return

def runEtags(cmds):
  # GNU etags and Ctags in etags mode take different options, so run each command until one succeeds
  errors = b''
  for cmd in cmds:
    result = subprocess.run(cmd, stdout = subprocess.PIPE, stderr = subprocess.PIPE, shell=True)
    if not result.returncode: return
    errors += result.stderr
  # do not print the commands since their huge file lists obscure the problem
  sys.stderr.write(errors.decode(errors = 'replace'))
  print('Unable to generate TAGS with etags')
  sys.exit(1)

def createTagsBlock(flist,ctagscmd,etagfile,ctagfile):
  frlist = [os.path.relpath(path,os.getcwd()) for path in flist]
  # GNU etags parses Markdown with its C fallback parser, so list Markdown files without parsing them
  mdlist = [f for f in frlist if f.endswith('.md')]
  srclist = [f for f in frlist if not f.endswith('.md')]

  if srclist:
    etagsargs = ' -o '+shlex.quote(etagfile)+' '+' '.join(map(shlex.quote, srclist))
    runEtags(['etags -a'+etagsargs])
  if mdlist:
    etagsargs = ' -o '+shlex.quote(etagfile)+' '+' '.join(map(shlex.quote, mdlist))
    # Exuberant and Universal Ctags in etags mode reject --language=none, so run them without it
    runEtags(['etags -a --language=none'+etagsargs, 'etags -a'+etagsargs])

  # linux can use '--tag-relative=yes --langmap=c:+.cu'. For others [Mac,bsd] try running ctags in root directory - with relative path to file
  if ctagfile:
    ctagsargs = ' -a -f '+shlex.quote(ctagfile)+' '+' '.join(map(shlex.quote, frlist))
    status = subprocess.call(ctagscmd+' --fields=+l --tag-relative=yes --langmap=c:+.cu -I PeNS,PeOP'+ctagsargs, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    if status:
      status = subprocess.call(ctagscmd+ctagsargs, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
      if status:
        raise RuntimeError("Error running ctags")
  return

def processDir(flist, dirpath, dirnames, filenames):
  newls = []
  gsfx = ['.py','.c','.cu','.F','.F90','.h','.h90','.tex','.cxx','.hh','makefile','.bib','.jl','.md','.hpp','.cpp']
  bpfx = ['.#']
  hsfx = ['.html']
  bsfx = ['.py.html','.c.html','.F.html','.h.html','.tex.html','.cxx.html','.hh.html','makefile.html','.gcov.html','.cu.html','.cache.html']
  for l in filenames:
    if l.endswith(tuple(gsfx)) and not l.startswith(tuple(bpfx)):
      newls.append(l)
    elif l.endswith(tuple(hsfx)) and not l.endswith(tuple(bsfx)) and l != 'index.html':
      # if html - and not bad suffix - and not index.html - then add to etags-list
      newls.append(l)
  if newls: flist.extend([os.path.join(dirpath,name) for name in newls])

  # exclude 'petsc/docs/' only (and not docs/ in other locations)
  for exname in ['docs']:
    if exname in dirnames and os.path.realpath(dirpath) == os.path.realpath(os.getcwd()):
      dirnames.remove(exname)

  # One-level unique dirs
  for exname in ['.claude', '.git', 'output', 'externalpackages', 'ftn-auto', 'lib', 'systems']:
    if exname in dirnames:
      dirnames.remove(exname)
  # check for configure generated PETSC_ARCHes
  rmnames=[]
  for name in dirnames:
    if os.path.isdir(os.path.join(dirpath,name,'petsc','conf')):
      rmnames.append(name)
  for rmname in rmnames:
    dirnames.remove(rmname)
  return

def findCtags():
  # return the first Universal Ctags in PATH, else the first Exuberant Ctags, else the first ctags
  ectags = anyctags = None
  seen = set()
  for bindir in os.environ.get('PATH','').split(os.pathsep):
    if not bindir: continue
    # Debian can install Universal Ctags as ctags-universal, and BSD packages as uctags
    for name in ['ctags', 'ctags-universal', 'uctags']:
      path = os.path.join(bindir,name)
      realpath = os.path.realpath(path)
      if realpath in seen or not (os.path.isfile(path) and os.access(path, os.X_OK)): continue
      seen.add(realpath)
      # skip a ctags that does not run, such as a script with a missing interpreter
      try: version = subprocess.run([path,'--version'],stdout = subprocess.PIPE, stderr = subprocess.PIPE).stdout
      except OSError: continue
      if b'Universal Ctags' in version: return path
      if not ectags and b'Exuberant Ctags' in version: ectags = path
      if not anyctags: anyctags = path
  return ectags or anyctags

def main(ctags):
  try: os.unlink('TAGS')
  except: pass
  try: os.unlink('ETAGS')
  except: pass
  ctagspath = findCtags()
  if ctags and not ctagspath:
    print('ctags not found, skipping CTAGS')
    ctags = 0
  ctagscmd = shlex.quote(ctagspath) if ctags else None
  etagfile = os.path.join(os.getcwd(),'ETAGS')
  if ctags:
    try: os.unlink('CTAGS')
    except: pass
    ctagfile = os.path.join(os.getcwd(),'CTAGS')
  else:
    ctagfile = None
  flist = []
  if os.path.exists('.git'):
    # walk the tree if git cannot use .git, for example a link to a pruned worktree
    try:
      output = subprocess.check_output(['git', 'ls-files', '--', ':!systems', ':!.claude', ':!.agents',
                                        ':!share/petsc/datafiles', ':!*/output/*', ':!*.png', ':!*.pdf',
                                        ':!*.ps', ':!*.ppt', ':!*.jpg'], stderr = subprocess.DEVNULL)
      flist = output.decode(sys.getfilesystemencoding()).splitlines()
    except (OSError, subprocess.CalledProcessError): pass
  if not flist:
    for dirpath, dirnames, filenames in os.walk(os.getcwd()):
      processDir(flist, dirpath, dirnames, filenames)
  createTags(flist,ctagscmd,etagfile,ctagfile)
  addFileNameTags(etagfile)
  try: os.unlink('ETAGS')
  except: pass

if __name__ ==  '__main__':
    if (len(sys.argv) > 1 and sys.argv[1] == "-noctags"): ctags = 0
    else: ctags = 1
    main(ctags)

