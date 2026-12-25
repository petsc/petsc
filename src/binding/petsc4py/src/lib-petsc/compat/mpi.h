#if !defined(PETSC4PY_COMPAT_MPI_H)
#define PETSC4PY_COMPAT_MPI_H

#if defined(MPI_ABI_VERSION) && MPI_ABI_VERSION >= 1

/*
  Fortran interoperability is outside the MPI ABI (MPI-5.0 section 20.4), so use
  section 20.4.5 handle serialization instead, as mpi4py does. Non-ABI Open MPI 6
  defines MPI_ABI_VERSION as -1, hence the version test.
*/

#undef  MPI_Fint
typedef int PETSC4PY_MPI_Fint;
#define MPI_Fint PETSC4PY_MPI_Fint

#undef  MPI_Comm_c2f
#define MPI_Comm_c2f MPI_Comm_toint

#endif /* MPI_ABI_VERSION >= 1 */

#if MPI_VERSION < 5

/* MPI_Comm_toint() and MPI_Comm_fromint() are new in MPI-5.0 section 20.4.5. */

#define MPI_Comm_toint(comm)  ((int)MPI_Comm_c2f(comm))
#define MPI_Comm_fromint(arg) MPI_Comm_f2c((MPI_Fint)(arg))

#endif /* MPI_VERSION < 5 */

#if defined(OPEN_MPI)

/*
 * The hackery below redefines the actual calls to 'MPI_Init()' and
 * 'MPI_Init_thread()' in order to preload the main MPI dynamic
 * library with appropriate flags to 'dlopen()' ensuring global
 * availability of library symbols.
 */

#if !defined(OPENMPI_DLOPEN_LIBMPI) && defined(OMPI_MAJOR_VERSION)
#if OMPI_MAJOR_VERSION >= 3 && OMPI_MAJOR_VERSION < 10
#define OPENMPI_DLOPEN_LIBMPI 0
#endif
#endif

#if !defined(OPENMPI_DLOPEN_LIBMPI)
#define OPENMPI_DLOPEN_LIBMPI 1
#endif

#if OPENMPI_DLOPEN_LIBMPI
#if HAVE_DLOPEN

#if HAVE_DLFCN_H
  #include <dlfcn.h>
#else
  #if defined(__linux__)
    #define RTLD_LAZY     0x00001
    #define RTLD_NOW      0x00002
    #define RTLD_LOCAL    0x00000
    #define RTLD_GLOBAL   0x00100
    #define RTLD_NOLOAD   0x00004
    #define RTLD_NODELETE 0x01000
    #define RTLD_DEEPBIND 0x00008
  #elif defined(__APPLE__)
    #define RTLD_LAZY     0x1
    #define RTLD_NOW      0x2
    #define RTLD_LOCAL    0x4
    #define RTLD_GLOBAL   0x8
    #define RTLD_NOLOAD   0x10
    #define RTLD_NODELETE 0x80
    #define RTLD_FIRST    0x100
  #elif defined(__CYGWIN__)
    #define RTLD_LAZY     1
    #define RTLD_NOW      2
    #define RTLD_LOCAL    0
    #define RTLD_GLOBAL   4
  #endif
  #if defined(__cplusplus) || defined(c_plusplus)
  extern "C" {
  #endif
  extern void *dlopen(const char *, int);
  extern void *dlsym(void *, const char *);
  extern int   dlclose(void *);
  extern char *dlerror(void);
  #if defined(__cplusplus) || defined(c_plusplus)
  }
  #endif
#endif

#if !defined(RTLD_LAZY)
#define RTLD_LAZY 1
#endif
#if !defined(RTLD_NOW)
#define RTLD_NOW RTLD_LAZY
#endif
#if !defined(RTLD_LOCAL)
#define RTLD_LOCAL 0
#endif
#if !defined(RTLD_GLOBAL)
#define RTLD_GLOBAL RTLD_LOCAL
#endif

/*
static void * my_dlopen(const char *name, int mode) {
  void *handle;
  static int called = 0;
  if (!called) {
    called = 1;
    #if HAVE_DLFCN_H
    printf("HAVE_DLFCN_H: yes\n");
    #else
    printf("HAVE_DLFCN_H: no\n");
    #endif
    printf("\n");
    printf("RTLD_LAZY:    0x%X\n", RTLD_LAZY);
    printf("RTLD_NOW:     0x%X\n", RTLD_NOW);
    printf("RTLD_LOCAL:   0x%X\n", RTLD_LOCAL);
    printf("RTLD_GLOBAL:  0x%X\n", RTLD_GLOBAL);
    #if defined(RTLD_NOLOAD)
    printf("RTLD_NOLOAD:  0x%X\n", RTLD_NOLOAD);
    #endif
    printf("\n");
  }
  handle = dlopen(name, mode);
  printf("dlopen(\"%s\",0x%X) -> %p\n", name, mode, handle);
  printf("dlerror() -> %s\n\n", dlerror());
  return handle;
}
#define dlopen my_dlopen
*/

static void OPENMPI_dlopen_libmpi(void)
{
  void *handle = 0;
  int mode = RTLD_NOW | RTLD_GLOBAL;
#if defined(__APPLE__)
  /* macOS */
  #if defined(RTLD_NOLOAD)
  mode |= RTLD_NOLOAD;
  #endif
  #if defined(OMPI_MAJOR_VERSION)
  #if OMPI_MAJOR_VERSION == 3
  if (handle == NULL) handle = dlopen("libmpi.40.dylib", mode);
  #elif OMPI_MAJOR_VERSION == 2
  if (handle == NULL) handle = dlopen("libmpi.20.dylib", mode);
  #elif OMPI_MAJOR_VERSION == 1 && OMPI_MINOR_VERSION >= 10
  if (handle == NULL) handle = dlopen("libmpi.12.dylib", mode);
  #elif OMPI_MAJOR_VERSION == 1 && OMPI_MINOR_VERSION >= 6
  if (handle == NULL) handle = dlopen("libmpi.1.dylib", mode);
  #elif OMPI_MAJOR_VERSION == 1
  if (handle == NULL) handle = dlopen("libmpi.0.dylib", mode);
  #endif
  #endif
  if (handle == NULL) handle = dlopen("libmpi.dylib", mode);
#else
  /* GNU/Linux and others */
  #if defined(RTLD_NOLOAD)
  mode |= RTLD_NOLOAD;
  #endif
  #if defined(OMPI_MAJOR_VERSION)
  #if OMPI_MAJOR_VERSION >= 10 /* IBM Spectrum MPI */
  if (handle == NULL) handle = dlopen("libmpi_ibm.so.2", mode);
  if (handle == NULL) handle = dlopen("libmpi_ibm.so.1", mode);
  if (handle == NULL) handle = dlopen("libmpi_ibm.so", mode);
  #elif OMPI_MAJOR_VERSION == 3
  if (handle == NULL) handle = dlopen("libmpi.so.40", mode);
  #elif OMPI_MAJOR_VERSION == 2
  if (handle == NULL) handle = dlopen("libmpi.so.20", mode);
  #elif OMPI_MAJOR_VERSION == 1 && OMPI_MINOR_VERSION >= 10
  if (handle == NULL) handle = dlopen("libmpi.so.12", mode);
  #elif OMPI_MAJOR_VERSION == 1 && OMPI_MINOR_VERSION >= 6
  if (handle == NULL) handle = dlopen("libmpi.so.1", mode);
  #elif OMPI_MAJOR_VERSION == 1
  if (handle == NULL) handle = dlopen("libmpi.so.0", mode);
  #endif
  #endif
  if (handle == NULL) handle = dlopen("libmpi.so", mode);
#endif
}

static PetscErrorCode PetscInitialize_OpenMPI(int *argc,char ***args,
                                              const char file[],
                                              const char help[])
{
  OPENMPI_dlopen_libmpi();
  return PetscInitialize(argc,args,file,help);
}
#undef  PetscInitialize
#define PetscInitialize PetscInitialize_OpenMPI

#endif /* HAVE_DLOPEN */
#endif /* OPENMPI_DLOPEN_LIBMPI */

#endif /* OPEN_MPI */

#endif/*PETSC4PY_COMPAT_MPI_H*/
