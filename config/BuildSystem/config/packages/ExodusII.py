import config.package

class Configure(config.package.CMakePackage):
  def __init__(self, framework):
    config.package.CMakePackage.__init__(self, framework)
    self.gitcommit         = 'v2026-08-11'
    self.download          = ['git://https://github.com/sandialabs/seacas.git','https://github.com/sandialabs/seacas/archive/'+self.gitcommit+'.tar.gz']
    self.downloaddirnames  = ['seacas']
    self.functions         = ['ex_close']
    self.includes          = ['exodusII.h']
    self.liblist           = [['libexodus.a'], ]
    return

  def setupHelp(self, help):
    config.package.CMakePackage.setupHelp(self,help)
    import nargs
    # PETSc does not need the Fortran bindings, however some Fortran examples use it, so it must be enabled when testing and not using --with-fc=0
    help.addArgument('EXODUSII', '-with-exodusii-fortran-bindings', nargs.ArgBool(None, 0, 'Use/build ExodusII Fortran bindings (PETSc does not need it)'))

  def setupDependencies(self, framework):
    config.package.CMakePackage.setupDependencies(self, framework)
    self.pnetcdf = framework.require('config.packages.PnetCDF', self)
    self.netcdf  = framework.require('config.packages.netCDF', self)
    self.hdf5    = framework.require('config.packages.HDF5', self)
    self.deps = [self.hdf5,self.netcdf,self.pnetcdf]
    return

  def formCMakeConfigureArgs(self):
    import os
    import shlex
    import sys
    if not self.cmake.found:
      raise RuntimeError('CMake > 2.5 is needed to build ExodusII\nSuggest adding --download-cmake to ./configure arguments')
    if 'with-exodusii-fortran-bindings' in self.framework.clArgDB and self.argDB['with-exodusii-fortran-bindings'] and not hasattr(self.setCompilers, 'FC'):
      raise RuntimeError('ExodusII Fortran bindings requested but no Fortran compiler detected')

    args = config.package.CMakePackage.formCMakeConfigureArgs(self)

    args.append('-DPYTHON_EXECUTABLE:PATH='+sys.executable)
    args.append('-DPythonInterp_FIND_VERSION:STRING={0}.{1}'.format(sys.version_info[0],sys.version_info[1]))
    args.append('-DACCESSDIR:PATH='+self.installDir)
    args.append('-DSeacas_ENABLE_SEACASExodus:BOOL=ON')
    if self.argDB['with-exodusii-fortran-bindings'] and hasattr(self.setCompilers, 'FC'):
      args.append('-DSeacas_ENABLE_Fortran:BOOL=ON')
      args.append('-DSeacas_ENABLE_SEACASExoIIv2for32:BOOL=ON')
      args.append('-DSeacas_ENABLE_SEACASExoIIv2for:BOOL=ON')
      args.append('-DSeacas_ENABLE_SEACASExodus_for:BOOL=ON')
      args.append('-DSEACASProj_SKIP_FORTRANCINTERFACE_VERIFY_TEST:BOOL=ON')
    else:
      args.append('-DSeacas_ENABLE_Fortran:BOOL=OFF')
      args.append('-DSeacas_ENABLE_SEACASExoIIv2for32:BOOL=OFF')
      args.append('-DSeacas_ENABLE_SEACASExoIIv2for:BOOL=OFF')
      args.append('-DSeacas_ENABLE_SEACASExodus_for:BOOL=OFF')
    # exodiff requires a whole new set of dependencies so it is now disabled
    args.append('-DSeacas_ENABLE_SEACASExodiff:BOOL=OFF')
    args.append('-DSeacas_ENABLE_SEACASExotxt:BOOL=OFF')
    args.append('-DTPL_ENABLE_Matio:BOOL=OFF')
    args.append('-DTPL_ENABLE_Netcdf:BOOL=ON')
    args.append('-DTPL_ENABLE_Pnetcdf:BOOL=ON')
    args.append('-DTPL_Netcdf_Enables_PNetcdf:BOOL=ON')
    args.append('-DTPL_ENABLE_MPI:BOOL=ON')
    args.append('-DTPL_ENABLE_Pamgen:BOOL=OFF')
    args.append('-DTPL_ENABLE_CGNS:BOOL=OFF')
    args.append('-DTPL_ENABLE_fmt=OFF')
    rpaths = [os.path.join(self.installDir, 'lib')]
    for name, package in [('HDF5', self.hdf5), ('Netcdf', self.netcdf), ('Pnetcdf', self.pnetcdf)]:
      includes, libs = self.getCMakeDependencyFlags(package)
      args.append(shlex.quote('-DTPL_'+name+'_LIBRARIES:STRING='+';'.join(libs)))
      if includes:
        args.append(shlex.quote('-DTPL_'+name+'_INCLUDE_DIRS:STRING='+';'.join(includes)))
      rpaths.extend(lib[2:] for lib in libs if lib.startswith('-L') and os.path.isabs(lib[2:]))
    # TriBITS passes -L entries as link flags, which CMake does not include in the runtime path.
    args.append(shlex.quote('-DCMAKE_INSTALL_RPATH:STRING='+';'.join(dict.fromkeys(rpaths))))
    if self.checkSharedLibrariesEnabled():
      args.append('-DSEACASExodus_ENABLE_SHARED:BOOL=ON')
    return args

  def generateLibList(self, framework):
    ''' '''
    if self.argDB['with-exodusii-fortran-bindings'] and hasattr(self.setCompilers, 'FC'):
      self.liblist = [['libexoIIv2for32.a',] + libs for libs in self.liblist] + self.liblist
    return config.package.Package.generateLibList(self, framework)
