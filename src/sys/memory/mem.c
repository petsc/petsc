#define PETSC_DESIRE_FEATURE_TEST_MACROS /* for getpagesize() with c89 */
#include <petscsys.h>                    /*I "petscsys.h" I*/
#if PetscDefined(HAVE_PWD_H)
  #include <pwd.h>
#endif
#include <ctype.h>
#include <sys/stat.h>
#if PetscDefined(HAVE_UNISTD_H)
  #include <unistd.h>
#endif
#if PetscDefined(HAVE_SYS_UTSNAME_H)
  #include <sys/utsname.h>
#endif
#include <fcntl.h>
#include <time.h>
#if PetscDefined(HAVE_SYS_SYSTEMINFO_H)
  #include <sys/systeminfo.h>
#endif

#if PetscDefined(HAVE_SYS_RESOURCE_H)
  #include <sys/resource.h>
#endif
#if PetscDefined(HAVE_SYS_PROCFS_H)
  /* #include <sys/int_types.h> Required if using gcc on solaris 2.6 */
  #include <sys/procfs.h>
#endif
#if PetscDefined(HAVE_FCNTL_H)
  #include <fcntl.h>
#endif

/*@
  PetscMemoryGetCurrentUsage - Returns the current resident set size (memory used)
  for the program.

  Not Collective

  Output Parameter:
. mem - memory usage in bytes

  Options Database Keys:
+ -memory_view (true|false)     - Print memory usage at end of run to `PETSC_VIEWER_STDOUT_WORLD`
. -log_view_memory (true|false) - Display memory information for each logged event
- -malloc_view [filename]       - Print usage of `PetscMalloc()` in `PetscFinalize()`

  Level: intermediate

  Notes:
  The memory usage reported here includes all Fortran arrays
  (that may be used in application-defined sections of code).
  This routine thus provides a more complete picture of memory
  usage than `PetscMallocGetCurrentUsage()` for codes that employ Fortran with
  hardwired arrays.

  This value generally never decreases during a run even if the application has freed much of its memory that it allocated

.seealso: `PetscMallocGetMaximumUsage()`, `PetscMemoryGetMaximumUsage()`, `PetscMallocGetCurrentUsage()`, `PetscMemorySetGetMaximumUsage()`, `PetscMemoryView()`
@*/
PetscErrorCode PetscMemoryGetCurrentUsage(PetscLogDouble *mem)
{
#if PetscDefined(USE_PROCFS_FOR_SIZE)
  FILE      *file;
  int        fd;
  char       proc[PETSC_MAX_PATH_LEN];
  prpsinfo_t prusage;
#elif PetscDefined(USE_SBREAK_FOR_SIZE)
  long *ii = sbreak(0);
  int   fd = ii - (long *)0;
#elif PetscDefined(USE_PROC_FOR_SIZE) && PetscDefined(HAVE_GETPAGESIZE)
  FILE *file;
  char  proc[PETSC_MAX_PATH_LEN];
  int   mm, rss, err;
#elif PetscDefined(HAVE_GETRUSAGE)
  static struct rusage temp;
#endif

  PetscFunctionBegin;
#if PetscDefined(USE_PROCFS_FOR_SIZE)

  PetscCall(PetscSNPrintf(proc, PETSC_STATIC_ARRAY_LENGTH(proc), "/proc/%d", getpid()));
  PetscCheck((fd = open(proc, O_RDONLY)) != -1, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "Unable to access system file %s to get memory usage data", file);
  PetscCheck(ioctl(fd, PIOCPSINFO, &prusage) != -1, PETSC_COMM_SELF, PETSC_ERR_FILE_READ, "Unable to access system file %s to get memory usage data", file);
  *mem = (PetscLogDouble)prusage.pr_byrssize;
  close(fd);

#elif PetscDefined(USE_SBREAK_FOR_SIZE)

  *mem = (PetscLogDouble)(8 * fd - 4294967296); /* 2^32 - upper bits */

#elif PetscDefined(USE_PROC_FOR_SIZE) && PetscDefined(HAVE_GETPAGESIZE)
  PetscCall(PetscSNPrintf(proc, PETSC_STATIC_ARRAY_LENGTH(proc), "/proc/%d/statm", getpid()));
  PetscCheck((file = fopen(proc, "r")) != NULL, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "Unable to access system file %s to get memory usage data", proc);
  PetscCheck(fscanf(file, "%d %d", &mm, &rss) == 2, PETSC_COMM_SELF, PETSC_ERR_SYS, "Failed to read two integers (mm and rss) from %s", proc);
  *mem = ((PetscLogDouble)rss) * ((PetscLogDouble)getpagesize());
  err  = fclose(file);
  PetscCheck(!err, PETSC_COMM_SELF, PETSC_ERR_SYS, "fclose() failed on file");

#elif PetscDefined(HAVE_GETRUSAGE)
  getrusage(RUSAGE_SELF, &temp);
  #if PetscDefined(USE_KBYTES_FOR_SIZE)
  *mem = 1024.0 * ((PetscLogDouble)temp.ru_maxrss);
  #elif PetscDefined(USE_PAGES_FOR_SIZE) && PetscDefined(HAVE_GETPAGESIZE)
  *mem = ((PetscLogDouble)getpagesize()) * ((PetscLogDouble)temp.ru_maxrss);
  #else
  *mem = temp.ru_maxrss;
  #endif

#else
  *mem = 0.0;
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_INTERN PetscBool      PetscMemoryCollectMaximumUsage;
PETSC_INTERN PetscLogDouble PetscMemoryMaximumUsage;

PetscBool      PetscMemoryCollectMaximumUsage = PETSC_FALSE;
PetscLogDouble PetscMemoryMaximumUsage        = 0;

/*@
  PetscMemoryGetMaximumUsage - Returns the maximum resident set size (memory used)
  for the program since it started (the high water mark).

  Not Collective

  Output Parameter:
. mem - memory usage in bytes

  Options Database Keys:
+ -memory_view (true|false)     - Print memory usage at end of run to `PETSC_VIEWER_STDOUT_WORLD`
. -log_view_memory (true|false) - Print memory information per event
- -malloc_view [filename]       - Print usage of `PetscMalloc()` in `PetscFinalize()`

  Level: intermediate

  Note:
  The memory usage reported here includes all Fortran arrays
  (that may be used in application-defined sections of code).
  This routine thus provides a more complete picture of memory
  usage than `PetscMallocGetCurrentUsage()` for codes that employ Fortran with
  hardwired arrays.

.seealso: `PetscMallocGetMaximumUsage()`, `PetscMemoryGetCurrentUsage()`, `PetscMallocGetCurrentUsage()`,
          `PetscMemorySetGetMaximumUsage()`
@*/
PetscErrorCode PetscMemoryGetMaximumUsage(PetscLogDouble *mem)
{
  PetscFunctionBegin;
  PetscCheck(PetscMemoryCollectMaximumUsage == PETSC_TRUE, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "To use this function you must first call PetscMemorySetGetMaximumUsage()");
  *mem = PetscMemoryMaximumUsage;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscMemorySetGetMaximumUsage - Tells PETSc to monitor the maximum memory usage so that
  `PetscMemoryGetMaximumUsage()` will work.

  Not Collective

  Options Database Keys:
+ -memory_view (true|false)     - Print memory usage at end of run to `PETSC_VIEWER_STDOUT_WORLD`
. -log_view_memory (true|false) - Display memory information for each logged event
- -malloc_view [filename]       - Print usage of `PetscMalloc()` in `PetscFinalize()`

  Level: intermediate

.seealso: `PetscMallocGetMaximumUsage()`, `PetscMemoryGetCurrentUsage()`, `PetscMallocGetCurrentUsage()`,
          `PetscMemoryGetMaximumUsage()`
@*/
PetscErrorCode PetscMemorySetGetMaximumUsage(void)
{
  PetscFunctionBegin;
  PetscMemoryCollectMaximumUsage = PETSC_TRUE;
  PetscFunctionReturn(PETSC_SUCCESS);
}
