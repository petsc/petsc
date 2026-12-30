import config.package

class Configure(config.package.CMakePackage):
  def __init__(self, framework):
    config.package.CMakePackage.__init__(self, framework)
    self.version          = '7.9.0'
    self.maxversion       = '7.9.99'
    self.minversion       = '7.9.0'
    self.gitcommit        = 'v' + self.version
    self.versionname      = 'SUNDIALS_VERSION'
    self.download         = ['https://github.com/llnl/sundials.git']
    self.downloaddirnames = ['sundials']
    self.functions        = ['CVodeCreate', 'CVodeInit']
    self.includes         = ['sundials/sundials_config.h']
    self.complex          = 0
    self.precisions       = ['single', 'double']
    self.hastests         = 1
    self.builtafterpetsc  = 1
    self.linkedbypetsc    = 0
    self.need35policy     = True
    self.minCmakeVersion  = (3,18,0)

  def setupDependencies(self, framework):
    config.package.CMakePackage.setupDependencies(self, framework)
    self.scalar          = framework.require('PETSc.options.scalarTypes',self)
    self.setCompilers    = framework.require('config.setCompilers',self)
    self.sharedLibraries = framework.require('PETSc.options.sharedLibraries',self)
    self.hypre        = framework.require('config.packages.hypre',self)
    self.superlu_dist = framework.require('config.packages.SuperLU_DIST',self)
    self.blasLapack   = framework.require('config.packages.BlasLapack',self)
    self.mpi          = framework.require('config.packages.MPI',self)
    self.mathlib      = framework.require('config.packages.mathlib',self)
    self.cuda         = framework.require('config.packages.CUDA',self)
    self.hip          = framework.require('config.packages.HIP',self)
    self.sycl         = framework.require('config.packages.SYCL',self)
    self.openmp       = framework.require('config.packages.OpenMP',self)
    self.petsc4py     = framework.require('config.packages.petsc4py',self)
    self.odeps        = [self.hypre,self.cuda,self.hip,self.sycl,self.openmp,self.superlu_dist,self.petsc4py]
    self.deps         = [self.mpi,self.blasLapack,self.mathlib]

  def formCMakeConfigureArgs(self):
    import os
    args = config.package.CMakePackage.formCMakeConfigureArgs(self)
    args.append('-B../petsc-build') # needed by the SUNDIALS CMake sanity checker

    args.append('-DSUNDIALS_ENABLE_PYTHON=OFF')
    args.append('-DSUNDIALS_ENABLE_MPI=ON')
    if self.defaultIndexSize == 64:  args.append('-DSUNDIALS_INDEX_SIZE=64')
    else:  args.append('-DSUNDIALS_INDEX_SIZE=32')
    if self.scalar.precision == 'single': args.append('-DSUNDIALS_PRECISION=single')
    else: args.append('-DSUNDIALS_PRECISION=double')
    args.append('-DBLAS_LIBRARIES="'+self.libraries.toString(self.blasLapack.dlib)+'"')
    args.append('-DLAPACK_LIBRARIES="'+self.libraries.toString(self.blasLapack.dlib)+'"')
    if self.openmp.found:
      args.append('-DSUNDIALS_ENABLE_OPENMP=ON')
    if self.cuda.found:
      for place,item in enumerate(args):
        if item.find('-DCMAKE_CXX_COMPILER') >= 0:
          # one must change the compiler that mpicxx uses to the CUDA compiler here
          # there is no portable way to do this
          raise RuntimeError("No support for CUDA with SUNDIALS built from PETSc; please contribute an MR to fix this")
      args.append('-DSUNDIALS_ENABLE_CUDA=ON')
    elif self.hip.found:
      args.append('-DSUNDIALS_ENABLE_HIP=ON')
      for place,item in enumerate(args):
        if item.find('-DCMAKE_CXX_COMPILER') >= 0:
          # one must change the compiler that mpicxx uses to the HIP compiler here
          # there is no portable way to do this
          raise RuntimeError("No support for HIP with SUNDIALS built from PETSc; please contribute an MR to fix this")
    elif self.sycl.found:
      args.append('-DSUNDIALS_ENABLE_SYCL=ON')

    if self.superlu_dist.found and self.scalar.precision == 'double':
      args.append('-DSUNDIALS_ENABLE_SUPERLUDIST=ON')
      args.append('-DSUPERLUDIST_DIR="'+self.superlu_dist.directory+'"')

    if self.hypre.found:
      args.append('-DSUNDIALS_ENABLE_HYPRE=ON')
      args.append('-DHYPRE_DIR="'+self.hypre.directory+'"')

    args.append('-DSUNDIALS_ENABLE_C_EXAMPLES=OFF')
    args.append('-DSUNDIALS_ENABLE_CXX_EXAMPLES=OFF')
    args.append('-DSUNDIALS_ENABLE_FORTRAN_EXAMPLES=OFF')
    args.append('-DSUNDIALS_ENABLE_EXAMPLES_INSTALL=OFF')
    args.append('-DSUNDIALS_ENABLE_FORTRAN=OFF')

    args.append('-DSUNDIALS_ENABLE_PETSC=ON')
    if self.argDB['prefix'] and not 'package-prefix-hash' in self.argDB:
      args.append('-DPETSC_DIR='+os.path.abspath(os.path.expanduser(self.argDB['prefix'])))
      args.append('-DPETSC_ARCH=""')
    else:
      args.append('-DPETSC_DIR='+self.petscdir.dir)
      args.append('-DPETSC_ARCH='+self.arch)

    return args

  def configureLibrary(self):
    if not (self.sharedLibraries.useShared and self.setCompilers.dynamicLibraries):
      raise RuntimeError('SUNDIALS requires PETSc be built with shared libraries and dynamic loading because PETSc loads its CVODE interface at run time; rerun with --with-shared-libraries on a system that supports dynamic loading')
    config.package.CMakePackage.configureLibrary(self)

  def Install(self):
    '''Runs CMake and the build after PETSc is built, since SUNDIALS compiles against the PETSc libraries

       CMakePackage.Install() cannot be used because it runs CMake during configure
    '''
    import os

    output,err,ret  = config.package.Package.executeShellCommand('git describe --abbrev=12 --dirty --always --tags', checkCommand = config.package.Package.passCheckCommand, cwd=self.packageDir)
    if not err and not ret:
      self.foundversion = output

    args = self.formCMakeConfigureArgs()
    if self.download and self.argDB['download-'+self.downloadname.lower()+'-cmake-arguments']:
       args.append(self.argDB['download-'+self.downloadname.lower()+'-cmake-arguments'])
    args = ' '.join(args)

    if not self.cmake.found:
      raise RuntimeError('CMake not found, needed to build '+self.PACKAGE+'. Rerun configure with --download-cmake.')

    # effectively, this is 'make clean'
    folder = os.path.join(self.packageDir, 'petsc-build')
    if os.path.isdir(folder):
      import shutil
      shutil.rmtree(folder)
    os.mkdir(folder)

    # the libraries do not exist yet, so set the link line used by config/gmakefile.sundials directly
    if self.argDB['prefix'] and not 'package-prefix-hash' in self.argDB:
      self.directory = os.path.abspath(os.path.expanduser(self.argDB['prefix']))
      # the build after PETSc must use the installed PETSc
      carg = 'PETSC_DIR='+self.directory+' PETSC_ARCH="" '
    else:
      self.directory = os.path.join(self.petscdir.dir,self.arch)
      carg = ''
    self.lib_a = [os.path.join(self.directory,'lib','libsundials_cvode'),'-lsundials_sunnonlinsolpetscsnes -lsundials_nvecpetsc -lsundials_core']
    self.found = 1
    self.addMakeMacro('SUNDIALS_LIB',' '.join(map(self.libraries.getLibArgument, self.lib_a)))

    # delay the entire process, starting with CMake, until after the PETSc libraries are built
    self.addPost(os.path.join(self.packageDir,'petsc-build'),[carg + self.cmake.cmake + ' .. ' + args, self.make.make_jnp, '${OMAKE} install', 'cd ' + self.petscdir.dir + '; ' + self.make.make_jnp + ' -f config/gmakefile.sundials'])
    # PetscInitialize() loads libpetscsundials, so it must precede petsc4py stub generation
    if self.petsc4py.found: self.petsc4py.makeRules['petsc4pybuild'][0] += ' sundialsbuild'
    return self.installDir
