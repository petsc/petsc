/*
      Code for manipulating files.
*/
#include <petscsys.h>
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
#if PetscDefined(HAVE_DIRECT_H)
  #include <direct.h>
#endif
#if PetscDefined(HAVE_SYS_SYSTEMINFO_H)
  #include <sys/systeminfo.h>
#endif
#include <errno.h>

/*@
  PetscGetWorkingDirectory - Gets the current working directory.

  Not Collective

  Input Parameter:
. len - maximum length of `path`

  Output Parameter:
. path - holds the result value. The string should be long enough to hold the path, for example, `PETSC_MAX_PATH_LEN`

  Level: developer

.seealso: `PetscGetTmp()`, `PetscSharedTmp()`, `PetscSharedWorkingDirectory()`, `PetscGetHomeDirectory()`
@*/
PetscErrorCode PetscGetWorkingDirectory(char path[], size_t len)
{
  PetscFunctionBegin;
#if PetscDefined(HAVE_GETCWD)
  PetscCheck(getcwd(path, len) != NULL, PETSC_COMM_SELF, PETSC_ERR_LIB, "Error in getcwd() due to \"%s\"", strerror(errno));
#elif PetscDefined(HAVE__GETCWD)
  _getcwd(path, len);
#else
  SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP_SYS, "Could not find getcwd()");
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}
