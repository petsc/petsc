#include <petsc/private/petscimpl.h> /*I  "petscsys.h"   I*/

#if PetscDefined(USE_DEBUG)
PETSC_TLS PetscStack petscstack = {{NULL}, {NULL}, {0}, {0}, 0, 0, PETSC_BOOL3_UNKNOWN};
/* Set during initialization, before worker threads enter PETSc. */
PetscBool petscstackcheck = PETSC_FALSE;
#endif

#if PetscDefined(HAVE_SAWS)
  #include <petscviewersaws.h>

static PetscBool amsmemstack = PETSC_FALSE;

/*@
  PetscStackSAWsGrantAccess - Grants access of the PETSc stack frames to the SAWs publisher

  Collective on `PETSC_COMM_WORLD`?

  Level: developer

  Developer Notes:
  Cannot use `PetscFunctionBegin`/`PetscFunctionReturn()` or `PetscCallSAWs()` since it may be
  used within those routines

.seealso: `PetscObjectSetName()`, `PetscObjectSAWsViewOff()`, `PetscObjectSAWsTakeAccess()`
@*/
void PetscStackSAWsGrantAccess(void)
{
  if (amsmemstack == PETSC_TRUE) {
    /* ignore any errors from SAWs */
    (void)SAWs_Unlock();
  }
}

/*@
  PetscStackSAWsTakeAccess - Takes access of the PETSc stack frames from the SAWs publisher

  Collective on `PETSC_COMM_WORLD`?

  Level: developer

  Developer Notes:
  Cannot use `PetscFunctionBegin`/`PetscFunctionReturn()` or `PetscCallSAWs()` since it may be
  used within those routines

.seealso: `PetscObjectSetName()`, `PetscObjectSAWsViewOff()`, `PetscObjectSAWsGrantAccess()`
@*/
void PetscStackSAWsTakeAccess(void)
{
  if (amsmemstack == PETSC_TRUE) {
    /* ignore any errors from SAWs */
    (void)SAWs_Lock();
  }
}

/*@
  PetscStackViewSAWs - Publish PETSc's current debug call stack through the SAWs (Scientific Application Web server) so it can be inspected from a remote browser

  Logically Collective on `PETSC_COMM_WORLD`; No Fortran Support

  Level: developer

  Note:
  Only MPI process 0 publishes; other MPI processes immediately return success. In non-debug builds the stack contents are not published but the call still succeeds.

.seealso: `PetscStackView()`, `PetscStackSAWsViewOff()`, `PetscObjectSAWsViewOff()`
@*/
PetscErrorCode PetscStackViewSAWs(void)
{
  PetscMPIInt rank;

  PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
  if (rank) return PETSC_SUCCESS;
  #if PetscDefined(USE_DEBUG)
  PetscCallSAWs(SAWs_Register, "/PETSc/Stack/functions", petscstack.function, 20, SAWs_READ, SAWs_STRING);
  PetscCallSAWs(SAWs_Register, "/PETSc/Stack/__current_size", &petscstack.currentsize, 1, SAWs_READ, SAWs_INT);
  #endif
  amsmemstack = PETSC_TRUE;
  return PETSC_SUCCESS;
}

/*@
  PetscStackSAWsViewOff - Stop publishing the PETSc debug call stack through SAWs (Scientific Application Web server)

  Logically Collective

  Level: developer

  Note:
  No-op when `PetscStackViewSAWs()` was never called. Compiled to a no-op when PETSc is not configured `--with-saws`.

.seealso: `PetscStackViewSAWs()`, `PetscStackView()`, `PetscObjectSAWsViewOff()`
@*/
PetscErrorCode PetscStackSAWsViewOff(void)
{
  PetscFunctionBegin;
  if (amsmemstack == PETSC_FALSE) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCallSAWs(SAWs_Delete, "/PETSc/Stack");
  amsmemstack = PETSC_FALSE;
  PetscFunctionReturn(PETSC_SUCCESS);
}
#endif /* PETSC_HAVE_SAWS */

#if PetscDefined(USE_DEBUG)
PetscErrorCode PetscStackSetCheck(PetscBool check)
{
  petscstack.check = PetscBoolToBool3(check);
  return PETSC_SUCCESS;
}

PetscErrorCode PetscStackReset(void)
{
  memset(&petscstack, 0, sizeof(petscstack));
  petscstack.check = PETSC_BOOL3_UNKNOWN;
  return PETSC_SUCCESS;
}

// PetscClangLinter pragma disable: -fdoc-sowing-chars
/*@
  PetscStackView - Print the calling thread's default PETSc stack to an ASCII file

  Not Collective, No Fortran Support

  Input Parameter:
. file - the file pointer, or `NULL` to use `PETSC_STDERR`

  Level: developer

  Notes:
  In debug mode PETSc maintains a stack of the current function calls that can be used to help
  to quickly see where a problem has occurred, for example, when a signal is received. It is
  recommended to use the debugger if extensive information is needed to help debug the problem.

  If `file` is `PETSC_STDERR` (or `NULL`) then `PetscErrorPrintf()` is used to print the stack, otherwise `fprintf()` is used.

  The stack is maintained only when PETSc is configured `--with-debugging`; otherwise this becomes a no-op that returns `PETSC_SUCCESS`.

  Developer Note:
  The default stack is a global variable called `petscstack`.
  With thread safety enabled, this variable has a separate instance for each thread.

.seealso: `PetscAttachDebugger()`, `PetscStackCopy()`, `PetscStackPrint()`, `PetscStackSAWsGrantAccess()`, `PetscStackSAWsTakeAccess()`
@*/
PetscErrorCode PetscStackView(FILE *file)
{
  if (file == NULL) file = PETSC_STDERR;
  if (petscstack.currentsize < 0) {
    /* Error handlers cannot recover from a corrupted stack, so only report it here. */
    if (file == PETSC_STDERR) PetscCall((*PetscErrorPrintf)("PetscStack is corrupted with stack size %d. Check for missing or mismatched PetscFunctionBegin/PetscFunctionReturn.\n", petscstack.currentsize));
    else fprintf(file, "PetscStack is corrupted with stack size %d. Check for missing or mismatched PetscFunctionBegin/PetscFunctionReturn.\n", petscstack.currentsize);
  } else if (petscstack.currentsize == 0) {
    if (file == PETSC_STDERR) PetscCall((*PetscErrorPrintf)("No error traceback is available. Check for missing or mismatched PetscFunctionBegin/PetscFunctionReturn, including PetscFunctionBeginUser in main().\n"));
    else fprintf(file, "No error traceback is available. Check for missing or mismatched PetscFunctionBegin/PetscFunctionReturn, including PetscFunctionBeginUser in main().\n");
  } else {
    char *ptr = NULL;

    if (petscstack.currentsize > PETSCSTACKSIZE) {
      if (file == PETSC_STDERR) PetscCall((*PetscErrorPrintf)("Only the first %d of %d stack frames are available.\n", PETSCSTACKSIZE, petscstack.currentsize));
      else fprintf(file, "Only the first %d of %d stack frames are available.\n", PETSCSTACKSIZE, petscstack.currentsize);
    }

    if (file == PETSC_STDERR) {
      PetscCall((*PetscErrorPrintf)("The line numbers in the error traceback may not be exact.\n"));
      for (int i = PetscStackGetSize_Private(&petscstack) - 1, j = 1; i >= 0; --i, ++j) {
        if (petscstack.file[i] != NULL) PetscCall((*PetscErrorPrintf)("#%d %s() at %s:%d\n", j, petscstack.function[i], PetscCIFilename(petscstack.file[i]), PetscCILinenumber(petscstack.line[i])));
        else {
          PetscCall(PetscStrstr(petscstack.function[i], " ", &ptr));
          if (ptr == NULL) PetscCall((*PetscErrorPrintf)("#%d %s()\n", j, petscstack.function[i]));
          else PetscCall((*PetscErrorPrintf)("#%d %s\n", j, petscstack.function[i]));
        }
      }
    } else {
      fprintf(file, "The line numbers in the error traceback are not always exact.\n");
      for (int i = PetscStackGetSize_Private(&petscstack) - 1, j = 1; i >= 0; --i, ++j) {
        if (petscstack.file[i] != NULL) fprintf(file, "[%d] #%d %s() at %s:%d\n", PetscGlobalRank, j, petscstack.function[i], PetscCIFilename(petscstack.file[i]), PetscCILinenumber(petscstack.line[i]));
        else {
          PetscCall(PetscStrstr(petscstack.function[i], " ", &ptr));
          if (ptr == NULL) fprintf(file, "[%d] #%d %s()\n", PetscGlobalRank, j, petscstack.function[i]);
          else fprintf(file, "[%d] #%d %s\n", PetscGlobalRank, j, petscstack.function[i]);
        }
      }
    }
  }
  return PETSC_SUCCESS;
}

/*@
  PetscStackCopy - Copy the information from one PETSc stack to another

  Not Collective

  Input Parameter:
. sint - the stack to be copied from

  Output Parameter:
. sout - the stack to be copied to, this stack must already exist

  Level: developer

  Note:
  In debug mode PETSc maintains a stack of the current function calls that can be used to help
  to quickly see where a problem has occurred, for example, when a signal is received. It is
  recommended to use the debugger if extensive information is needed to help debug the problem.

.seealso: `PetscAttachDebugger()`, `PetscStackView()`
@*/
PetscErrorCode PetscStackCopy(PetscStack *sint, PetscStack *sout)
{
  if (sint != NULL) {
    for (int i = 0; i < PetscStackGetSize_Private(sint); ++i) {
      sout->function[i]     = sint->function[i];
      sout->file[i]         = sint->file[i];
      sout->line[i]         = sint->line[i];
      sout->petscroutine[i] = sint->petscroutine[i];
    }
    sout->currentsize = sint->currentsize;
  } else {
    sout->currentsize = 0;
  }
  return PETSC_SUCCESS;
}

// PetscClangLinter pragma disable: -fdoc-sowing-chars
/*@
  PetscStackPrint - Prints a given PETSc stack to an ASCII file

  Not Collective

  Input Parameters:
+ sint - the PETSc stack to print
- fp   - the file pointer

  Level: developer

  Notes:
  In debug mode PETSc maintains a stack of the current function calls that can be used to help
  to quickly see where a problem has occurred, for example, when a signal is received. It is
  recommended to use the debugger if extensive information is needed to help debug the problem.

  The default stack is a global variable called `petscstack`.
  With thread safety enabled, this variable has a separate instance for each thread.

  Developer Note:
  `PetscStackPrint()` and `PetscStackView()` should be merged into a single API.

.seealso: `PetscAttachDebugger()`, `PetscStackCopy()`, `PetscStackView()`
@*/
PetscErrorCode PetscStackPrint(PetscStack *sint, FILE *fp)
{
  if (sint != NULL) {
    if (sint->currentsize > PETSCSTACKSIZE) fprintf(fp, "Only the first %d of %d stack frames are available.\n", PETSCSTACKSIZE, sint->currentsize);
    for (int i = PetscStackGetSize_Private(sint) - 1; i >= 0; --i) {
      if (sint->file[i] != NULL) fprintf(fp, "      [%d]  %s() at %s:%d\n", PetscGlobalRank, sint->function[i], PetscCIFilename(sint->file[i]), PetscCILinenumber(sint->line[i]));
      else fprintf(fp, "      [%d]  %s()\n", PetscGlobalRank, sint->function[i]);
    }
  }
  return PETSC_SUCCESS;
}
#endif /* PetscDefined(USE_DEBUG) */
