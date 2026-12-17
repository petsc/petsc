import config.base
import config.package

class Configure(config.package.CMakePackage):
  def __init__(self, framework):
    config.package.CMakePackage.__init__(self, framework)
    self.version    = '4.5.2'
    self.gitcommit  = 'v' + self.version
    self.download   = ['git://https://github.com/cgns/cgns', 'https://github.com/cgns/cgns/archive/{}.tar.gz'.format(self.gitcommit)]
    self.functions  = ['cgp_close']
    self.includes   = ['cgnslib.h']
    self.liblist    = [['libcgns.a'],
                       ['libcgns.a', 'libhdf5.a']] # Sometimes they over-link

  def setupDependencies(self, framework):
    config.package.CMakePackage.setupDependencies(self, framework)
    self.hdf5 = framework.require('config.packages.HDF5', self)
    self.mpi = framework.require('config.packages.MPI',self)
    self.deps = [self.hdf5]
    self.odeps = [self.mpi]
    return

  def formCMakeConfigureArgs(self):
    import os
    import shlex

    args = config.package.CMakePackage.formCMakeConfigureArgs(self)
    args.append('-DCGNS_BUILD_SHARED:BOOL=ON')
    if not self.mpi.usingMPIUni:
      args.append('-DCGNS_ENABLE_PARALLEL:BOOL=ON')
      args.append('-DHDF5_NEED_MPI:BOOL=ON')
    includes, libs = self.getCMakeDependencyFlags(self.hdf5)
    args.append(shlex.quote('-DHDF5_DIR:PATH='+self.packageDir))
    args.append(shlex.quote('-DHDF5_INCLUDE_DIRS:STRING='+';'.join(includes)))
    args.append(shlex.quote('-DHDF5_LIBRARIES:STRING='+';'.join(libs)))
    args.append(shlex.quote('-DHDF5_VERSION:STRING='+self.hdf5.foundversion))
    args.append('-DHDF5_IS_PARALLEL:BOOL='+('ON' if self.hdf5.defines.get('HDF5_HAVE_PARALLEL') else 'OFF'))
    rpaths = [lib[2:] for lib in libs if lib.startswith('-L') and os.path.isabs(lib[2:])]
    if rpaths:
      args.append(shlex.quote('-DCMAKE_INSTALL_RPATH:STRING='+';'.join(dict.fromkeys(rpaths))))
    return args

  def updateControlFiles(self):
    import os

    # CGNS requests HDF5 in config mode before falling back to CMake's finder.
    with open(os.path.join(self.packageDir, 'hdf5-config.cmake'), 'w') as configFile:
      configFile.write('''set(HDF5_INCLUDE_DIR "${HDF5_INCLUDE_DIRS}")
foreach(component IN LISTS HDF5_FIND_COMPONENTS)
  if(component MATCHES "^(shared|static)$")
    string(TOUPPER "${component}" linkage)
    set(HDF5_${component}_C_FOUND TRUE)
    set(HDF5_C_${linkage}_LIBRARY "${HDF5_LIBRARIES}")
    add_library(hdf5-${component} INTERFACE IMPORTED)
    set_target_properties(hdf5-${component} PROPERTIES
      INTERFACE_INCLUDE_DIRECTORIES "${HDF5_INCLUDE_DIRS}"
      INTERFACE_LINK_LIBRARIES "${HDF5_LIBRARIES}")
  endif()
endforeach()
''')

  def configureLibrary(self):
    config.package.Package.configureLibrary(self)
    oldFlags = self.compilers.CPPFLAGS
    self.compilers.CPPFLAGS += ' '+self.headers.toString(self.include)
    if not self.checkCompile('#include "cgnslib.h"', '#if (CG_SIZEOF_SIZE < '+str(self.getDefaultIndexSize())+')\n#error incompatible CG_SIZEOF_SIZE\n#endif\n'):
      raise RuntimeError('CGNS specified is incompatible!\n--with-64-bit-indices option requires CGNS built with CGNS_ENABLE_64BIT.\nSuggest using --download-cgns for a compatible CGNS')
    self.compilers.CPPFLAGS = oldFlags
    return
