import config.package

#    We do not use CMAKE for OpenBLAS the cmake for OpenBLAS
#       does not have an install rule https://github.com/xianyi/OpenBLAS/issues/957
#       fails on mac due to argument list too long https://github.com/xianyi/OpenBLAS/issues/977
#       does not support 64-bit integers with INTERFACE64

# OpenBLAS is not always valgrind clean
# dswap_k_SANDYBRIDGE (in /usr/lib/openblas-base/libblas.so.3)

class Configure(config.package.Package):
  def __init__(self, framework):
    config.package.Package.__init__(self, framework)
    self.version                = '0.3.34'
    self.gitcommit              = 'v'+self.version
    self.versionname            = 'OPENBLAS_VERSION'
    self.download               = ['git://https://github.com/xianyi/OpenBLAS.git','https://github.com/xianyi/OpenBLAS/archive/'+self.gitcommit+'.tar.gz']
    self.versioninclude         = 'openblas_config.h'
    self.functions              = ['openblas_get_config']
    self.liblist                = [['libopenblas.a']]
    self.precisions             = ['single','double']
    self.buildLanguages         = ['C','FC']
    self.usespthreads           = 0

  def __str__(self):
    output  = config.package.Package.__str__(self)
    if self.usespthreads: output += '  using pthreads; use export OPENBLAS_NUM_THREADS=<p> to control the number of threads\n'
    return output

  def setupHelp(self, help):
    config.package.Package.setupHelp(self,help)
    import nargs
    help.addArgument('OPENBLAS', '-download-openblas-64-bit-blas-indices', nargs.ArgBool(None, 0, 'Use 64-bit integers for OpenBLAS (deprecated: use --with-64-bit-blas-indices'))
    help.addArgument('OPENBLAS', '-download-openblas-use-pthreads', nargs.ArgBool(None, 0, 'Use pthreads for OpenBLAS'))
    help.addArgument('OPENBLAS', '-download-openblas-make-options=<options>', nargs.Arg(None, None, 'additional options for building OpenBLAS'))
    return

  def setupDependencies(self, framework):
    config.package.Package.setupDependencies(self, framework)
    self.make            = framework.require('config.packages.make',self)
    self.openmp          = framework.require('config.packages.OpenMP',self)
    self.pthread         = framework.require('config.packages.pthread',self)

  def getSearchDirectories(self):
    import os
    return [os.path.join('/usr','local')]

  def configureLibrary(self):
    import os
    config.package.Package.configureLibrary(self)
    if self.found:
      # TODO: Use openblas_get_config() to determine use of OpenMP for prebuilt OpenBLAS libraries
      if not hasattr(self,'usesopenmp'): self.usesopenmp = 'unknown'
      if self.directory:
        self.libDir = os.path.join(self.directory,self.libDirs[0])
        self.include = [os.path.join(self.directory,'include')]
      else:
        self.libDir = None
      self.checkIndexSize()
      self.checkRunTimeIndexSize()
    if not hasattr(self,'known64'): self.known64 = 'unknown'
    return

  def checkRunTimeIndexSize(self):
    '''Checks that the OpenBLAS library loaded at run time has the integer size given by openblas_config.h'''
    if self.argDB['with-batch'] or getattr(self,'known64','unknown') == 'unknown': return
    import os
    includes = '#include <stdio.h>\n#include <string.h>\nchar *openblas_get_config(void);\n'
    body     = 'printf("%d %s\\n", strstr(openblas_get_config(), "USE64BITINT") != NULL, openblas_get_config());\n'
    oldLibs  = self.compilers.LIBS
    self.compilers.LIBS = self.libraries.toString(self.dlib)+' '+self.compilers.LIBS
    self.pushLanguage('C')
    (output, status) = self.outputRun(includes, body)
    self.popLanguage()
    self.compilers.LIBS = oldLibs
    lines = output.strip().splitlines()
    if status or not lines or lines[0][:2] not in ('0 ', '1 '):
      self.log.write('Unable to run a program to check the integer size of the OpenBLAS library loaded at run time\n')
      return
    runtime64 = lines[0].startswith('1 ')
    self.log.write('OpenBLAS loaded at run time: '+lines[0][2:]+'\n')
    if runtime64 != (self.known64 == '64'):
      raise RuntimeError('OpenBLAS headers in '+' '.join(self.include)+' give '+('64' if self.known64 == '64' else '32')+'-bit integers, but the OpenBLAS library loaded at run time uses '+('64' if runtime64 else '32')+'-bit integers\n'
                         +'openblas_get_config() of the loaded library: '+lines[0][2:]+'\n'
                         +'LD_LIBRARY_PATH (DYLD_LIBRARY_PATH on macOS) probably selects a different OpenBLAS library\n'
                         +'LD_LIBRARY_PATH='+os.environ.get('LD_LIBRARY_PATH','')+'\nDYLD_LIBRARY_PATH='+os.environ.get('DYLD_LIBRARY_PATH',''))
    return

  def checkIndexSize(self):
    '''Determines from openblas_config.h if OpenBLAS uses 64-bit integers'''
    if not self.include: return
    oldFlags = self.compilers.CPPFLAGS
    self.compilers.CPPFLAGS += ' '+self.headers.toString(self.include)
    if self.checkCompile('#include <openblas_config.h>', '#if !defined(OPENBLAS_USE64BITINT)\n#error 32-bit integers\n#endif\n'):
      self.known64 = '64'
    elif self.checkCompile('#include <openblas_config.h>', ''):
      self.known64 = '32'
    self.compilers.CPPFLAGS = oldFlags
    self.log.write('OpenBLAS integer size from openblas_config.h: '+getattr(self,'known64','unknown')+'\n')
    return

  def versionToStandardForm(self,ver):
    '''Converts from " OpenBLAS 0.3.6<.dev> " to standard 0.3.6 format'''
    import re
    ver = re.match(r"\s*OpenBLAS\s*([0-9\.]+)\s*",ver).group(1)
    if ver.endswith('.'): ver = ver[0:-1]
    return ver

  def Install(self):
    import os

    # OpenBLAS handles its own compiler optimization options
    cmdline = 'CC='+self.compilers.CC+' '
    cmdline += 'FC='+self.compilers.FC+' '
    if self.argDB['download-openblas-64-bit-blas-indices'] or self.argDB['with-64-bit-blas-indices']:
      cmdline += " INTERFACE64=1 "
      self.known64 = '64'
    else:
      self.known64 = '32'
    if 'download-openblas-make-options' in self.argDB and self.argDB['download-openblas-make-options']:
      cmdline+=" "+self.argDB['download-openblas-make-options']
    if not self.argDB['with-shared-libraries']:
      cmdline += " NO_SHARED=1 "
    else:
      cmdline += " NO_STATIC=1 "
    cmdline += " MAKE_NB_JOBS="+str(self.make.make_np)+" "
    usespthreads = False
    if 'download-openblas-use-pthreads' in self.argDB and self.argDB['download-openblas-use-pthreads']:
      usespthreads = True
    if self.openmp.found and not usespthreads:
      cmdline += " USE_OPENMP=1 "
      self.usesopenmp = 'yes'
      # use the environmental variable OMP_NUM_THREADS to control the number of threads used
    else:
      cmdline += " USE_OPENMP=0 "
      self.usesopenmp = 'no'
      if 'download-openblas-use-pthreads' in self.argDB and self.argDB['download-openblas-use-pthreads']:
        if not self.pthread.found: raise RuntimeError("--download-openblas-use-pthreads option selected but pthreads is not available")
        self.usespthreads = 1
        cmdline += " USE_THREAD=1 "
        # use the environmental variable OPENBLAS_NUM_THREADS to control the number of threads used
      else:
        cmdline += " USE_THREAD=0 "
    cmdline += " NO_EXPRECISION=1 "
    cmdline += " shared "

    self.include = [os.path.join(self.installDir,'include')]
    blasDir = self.packageDir

    g = open(os.path.join(blasDir,'tmpmakefile'),'w')
    g.write(cmdline)
    g.close()
    if not self.installNeeded('tmpmakefile'): return self.installDir

    try:
      self.logPrintBox('Compiling OpenBLAS; this may take several minutes')
      config.package.Package.executeShellCommand('cd '+blasDir+' && '+self.make.make+' '+cmdline, timeout=2500, log = self.log)
    except RuntimeError as e:
      self.logPrint('Error running make on '+blasDir+': '+str(e))
      raise RuntimeError('Error running make on '+blasDir)
    try:
      self.logPrintBox('Installing OpenBLAS')
      config.package.Package.executeShellCommand('cd '+blasDir+' && '+self.make.make+' PREFIX='+self.installDir+' '+cmdline+' install', timeout=60, log = self.log)
    except RuntimeError as e:
      self.logPrint('Error moving '+blasDir+' libraries: '+str(e))
      raise RuntimeError('Error moving '+blasDir+' libraries')
    self.postInstall('tmpmakefile')
    return self.installDir
