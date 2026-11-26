import config.package
import os

# desul atomics (https://github.com/desul/desul)
class Configure(config.package.CMakePackage):
  def __init__(self, framework):
    config.package.CMakePackage.__init__(self, framework)
    self.gitcommit         = '83d26f34db50b4fefe30ed4db38b10e04c7a9384' # desul vendored by Kokkos-5.2.2 (kokkos tpls/desul-hash.txt)
    self.download          = ['git://https://github.com/desul/desul.git'] # a tarball would lack the blt submodule
    self.gitsubmodules     = ['external/blt']
    self.includes          = ['desul/atomics.hpp']
    self.liblist           = [['libdesul_atomics.a']]
    self.buildLanguages    = ['Cxx']
    self.minCxxVersion     = 'c++17'
    self.minCmakeVersion   = (3,25,2) # blt needs CUDA C++20 support for Kokkos-5.x
    self.skipMPIDependency = 1
    self.skippackagewithoptions = 1
    return

  def setupHelp(self, help):
    import nargs
    config.package.CMakePackage.setupHelp(self, help)
    help.addArgument(self.PACKAGE,'-with-'+self.package+'-dir=<dir>',nargs.ArgDir(None,None,'Indicate the root directory of the '+self.name+' installation',mustExist = 1))
    return

  def setupDependencies(self, framework):
    config.package.CMakePackage.setupDependencies(self, framework)
    self.setCompilers = framework.require('config.setCompilers',self)
    self.cuda         = framework.require('config.packages.CUDA',self)
    self.hip          = framework.require('config.packages.HIP',self)
    self.sycl         = framework.require('config.packages.SYCL',self)
    self.odeps        = [self.cuda,self.hip,self.sycl]
    return

  # the exported desul_atomics target must not reference blt libraries, which do not
  # exist when Kokkos links desul_atomics through find_package(desul)
  bltTargets = ['blt::cuda','blt::hip','blt::sycl','blt_cuda','blt_hip','blt_sycl']

  def exportFiles(self, prefix):
    '''Returns the CMake export files of desul_atomics installed in prefix'''
    import glob
    return glob.glob(os.path.join(prefix,'lib','cmake','desul','desul_atomics*.cmake'))

  def Install(self):
    installDir = config.package.CMakePackage.Install(self)
    for f in self.exportFiles(installDir):
      with open(f) as fd: content = fd.read()
      for blt in self.bltTargets:
        content = content.replace(blt,'')
      with open(f,'w') as fd: fd.write(content)
    return installDir

  def configureLibrary(self):
    config.package.CMakePackage.configureLibrary(self)
    for f in self.exportFiles(self.directory):
      with open(f) as fd: content = fd.read()
      if any(blt in content for blt in self.bltTargets):
        raise RuntimeError('The desul in '+self.directory+' cannot be used with Kokkos: '+f+' references blt targets.\nUse --download-desul, which removes them')
    return

  def formCMakeConfigureArgs(self):
    args = config.package.CMakePackage.formCMakeConfigureArgs(self)
    args.append('-DENABLE_TESTS=OFF')
    args.append('-DBLT_CXX_STD='+self.setCompilers.cxxDialectRange['Cxx'][0])
    # desul must be built with the same device backend as Kokkos
    if self.cuda.found:
      args.append('-DENABLE_CUDA=ON')
      if hasattr(self.cuda,'cudaArch'):
        args.append('-DCMAKE_CUDA_ARCHITECTURES='+self.cuda.cudaArchSingle())
      # pin the toolkit root so blt's find_package(CUDA) does not follow /usr/local/cuda to another version
      cudaDir = getattr(self.cuda, 'cudaDir', None)
      if cudaDir:
        args.append('-DCUDA_TOOLKIT_ROOT_DIR='+cudaDir)
        args.append('-DCUDAToolkit_ROOT='+cudaDir)
        # CMake's enable_language(CUDA) finds nvcc in PATH. Put the chosen toolkit's bin first, like kokkos.py does
        os.environ['PATH'] = os.path.join(cudaDir, 'bin') + ':' + os.getenv('PATH', '')
    elif self.hip.found:
      args.append('-DENABLE_HIP=ON')
      args = self.rmArgsStartsWith(args,'-DCMAKE_CXX_COMPILER')
      with self.Language('HIP'):
        args.append('-DCMAKE_CXX_COMPILER='+self.getCompiler())
      # pin ROCm so blt's BLTSetupHIP and hipcc do not follow the /opt/rocm symlink to a different ROCm version
      if hasattr(self.hip, 'hipDir'):
        args.append('-DROCM_PATH='+self.hip.hipDir)
        args.append('-DHIP_PATH='+self.hip.hipDir)
        args.append('-DROCM_ROOT_DIR='+self.hip.hipDir)
        # CMake's enable_language(HIP) finds hipcc in PATH. Put the chosen ROCm's bin first, like kokkos.py does for nvcc
        os.environ['ROCM_PATH'] = self.hip.hipDir
        os.environ['PATH'] = os.path.join(self.hip.hipDir, 'bin') + ':' + os.getenv('PATH', '')
      if hasattr(self.hip, 'hipArch'):
        args.append('-DCMAKE_HIP_ARCHITECTURES='+self.hip.hipArch)
    elif self.sycl.found:
      args.append('-DENABLE_SYCL=ON')
      # desul and blt add no -fsycl, so compile with PETSc's SYCL flags and link shared libraries with its SYCL linker flags
      args = self.rmArgsStartsWith(args,['-DCMAKE_CXX_COMPILER','-DCMAKE_CXX_FLAGS'])
      with self.Language('SYCL'):
        args.append('-DCMAKE_CXX_COMPILER='+self.getCompiler())
        syclFlags   = self.updatePackageCxxFlags(self.getCompilerFlags())
        syclLdFlags = self.getLinkerFlags().replace('"','\\"')
        # Kokkos defines DESUL_SYCL_DEVICE_GLOBAL_SUPPORTED for the INTEL_GEN/INTEL_PVC archs when the
        # SYCL device_global extension is available (kokkos cmake/kokkos_arch.cmake). An external desul
        # needs the same define or Lock_Array_SYCL.cpp compiles to an empty translation unit and
        # libdesul_atomics lacks the SYCL lock-array symbols that Kokkos links against
        haveDeviceGlobal = getattr(self.sycl,'syclArch',None) in ('gen','pvc') and self.checkCompile(
          '#include <sycl/sycl.hpp>\n','#if !defined(SYCL_EXT_ONEAPI_DEVICE_GLOBAL)\n#error not defined\n#endif\n')
        if haveDeviceGlobal: syclFlags += ' -DDESUL_SYCL_DEVICE_GLOBAL_SUPPORTED'
      for flags in ['CMAKE_CXX_FLAGS','CMAKE_CXX_FLAGS_DEBUG','CMAKE_CXX_FLAGS_RELEASE']:
        args.append('-D'+flags+':STRING="'+syclFlags+'"')
      args = self.addArgStartsWith(args,'-DCMAKE_SHARED_LINKER_FLAGS:STRING',syclLdFlags)
      # CMake's project() try-compile links an executable, which needs the SYCL linker flags
      # too: with an AOT target like -fsycl-targets=spir64_gen, ocloc requires the device
      # from -Xsycl-target-backend "-device ..." at executable link time
      args = self.addArgStartsWith(args,'-DCMAKE_EXE_LINKER_FLAGS:STRING',syclLdFlags)
      # SYCL needs no toolkit pin: desul/blt compile with the SYCL compiler itself, which locates oneAPI
    # never pass -DENABLE_OPENMP=ON: desul has no OpenMP host/device dispatch, so device code takes the host path
    return args
