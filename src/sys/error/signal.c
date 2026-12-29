/*
      Routines to handle signals the program will receive.
    Usually this will call the error handlers.
*/
#include <petsc/private/petscimpl.h> /*I   "petscsys.h"   I*/
#include <signal.h>
#include <stdlib.h> /* for _Exit() */

// Signals deliberately not caught: ABRT, ALRM, CHLD, CONT, INT, KILL, TSTP, USR1, USR2
static const int PetscCaughtSignals[] = {
#if !PetscDefined(MISSING_SIGBUS)
  SIGBUS,
#endif
#if !PetscDefined(MISSING_SIGFPE)
  SIGFPE,
#endif
#if !PetscDefined(MISSING_SIGHUP)
  SIGHUP,
#endif
#if !PetscDefined(MISSING_SIGILL)
  SIGILL,
#endif
#if !PetscDefined(MISSING_SIGPIPE)
  SIGPIPE,
#endif
#if !PetscDefined(MISSING_SIGQUIT)
  SIGQUIT,
#endif
#if !PetscDefined(MISSING_SIGSEGV)
  SIGSEGV,
#endif
#if !PetscDefined(MISSING_SIGSYS)
  SIGSYS,
#endif
#if !PetscDefined(MISSING_SIGTERM) && !PetscDefined(HAVE_OPENMPI)
  // Open MPI can use SIGTERM to stop all its processes. Catching it would print many confusing PETSc error messages.
  SIGTERM,
#endif
#if !PetscDefined(MISSING_SIGTRAP)
  SIGTRAP,
#endif
#if !PetscDefined(MISSING_SIGURG)
  SIGURG,
#endif
};

#if !defined(PETSC_SIGNAL_CAST)
  #define PETSC_SIGNAL_CAST
#endif

#if PetscDefined(HAVE_STRUCT_SIGACTION)
typedef struct sigaction PetscSignalAction;
#else
typedef void (*PetscSignalAction)(int sig);
#endif

static PetscClassId SIGNAL_CLASSID = 0;

struct SH {
  PetscClassId classid;
  PetscErrorCode (*handler)(int, void *);
  void             *ctx;
  PetscBool         installed;                                               // PetscPushSignalHandler() replaced the dispositions for this entry
  PetscSignalAction replaced[PETSC_STATIC_ARRAY_LENGTH(PetscCaughtSignals)]; // dispositions that PetscPushSignalHandler() replaced for this entry
  struct SH        *previous;
};
static struct SH *sh = NULL;

/* Called by MPI_Abort() to suppress user-registered atexit()/on_exit() functions.
   See discussion at https://gitlab.com/petsc/petsc/-/merge_requests/2745.
*/
static void MyExit(void)
{
  _Exit(MPI_ERR_OTHER);
}

/*
    PetscSignalHandler_Private - This is the signal handler called by the system. This calls
             any signal handler set by PETSc or the application code.

   Input Parameter:
.    sig - integer code indicating the type of signal
*/
static void PetscSignalHandler_Private(int sig)
{
  PetscErrorCode ierr;

  if (sh == NULL || sh->handler == NULL) ierr = PetscSignalHandlerDefault(sig, NULL);
  else {
    if (sh->classid != SIGNAL_CLASSID) SETERRABORT(PETSC_COMM_WORLD, PETSC_ERR_COR, "Signal object has been corrupted");
    ierr = (*sh->handler)(sig, sh->ctx);
  }
  if (ierr) PETSCABORT(PETSC_COMM_WORLD, PETSC_ERR_COR);
}

// Install func as the disposition of sig and save the replaced disposition in old. An ignored SIGHUP stays ignored.
static PetscErrorCode PetscSignalSet_Private(int sig, void (*func)(int), PetscSignalAction *old)
{
#if PetscDefined(HAVE_STRUCT_SIGACTION)
  struct sigaction action;
#endif

  PetscFunctionBegin;
#if PetscDefined(HAVE_STRUCT_SIGACTION)
  PetscCheck(sigaction(sig, NULL, old) == 0, PETSC_COMM_SELF, PETSC_ERR_SYS, "sigaction() failed to query signal %d", sig);
  #if !PetscDefined(MISSING_SIGHUP)
  if (sig == SIGHUP && old->sa_handler == SIG_IGN) {
    PetscCall(PetscInfo(NULL, "SIGHUP previously set to ignore, therefore not changing its signal handler\n"));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  #endif
  PetscCall(PetscMemzero(&action, sizeof(action)));
  action.sa_handler = func;
  sigemptyset(&action.sa_mask);
  #if defined(SA_RESTART)
  action.sa_flags = SA_RESTART; // match the BSD semantics of signal() on most systems
  #endif
  PetscCheck(sigaction(sig, &action, NULL) == 0, PETSC_COMM_SELF, PETSC_ERR_SYS, "sigaction() failed to set signal %d", sig);
#else
  *old = signal(sig, PETSC_SIGNAL_CAST func);
  PetscCheck(*old != SIG_ERR, PETSC_COMM_SELF, PETSC_ERR_SYS, "signal() failed to set signal %d", sig);
  #if !PetscDefined(MISSING_SIGHUP)
  if (sig == SIGHUP && *old == SIG_IGN) {
    PetscCall(PetscInfo(NULL, "SIGHUP previously set to ignore, therefore not changing its signal handler\n"));
    PetscCheck(signal(sig, SIG_IGN) != SIG_ERR, PETSC_COMM_SELF, PETSC_ERR_SYS, "signal() failed to set signal %d", sig);
  }
  #endif
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Restore the disposition of sig saved by PetscSignalSet_Private()
static PetscErrorCode PetscSignalRestore_Private(int sig, const PetscSignalAction *old)
{
  PetscFunctionBegin;
#if PetscDefined(HAVE_STRUCT_SIGACTION)
  PetscCheck(sigaction(sig, old, NULL) == 0, PETSC_COMM_SELF, PETSC_ERR_SYS, "sigaction() failed to restore signal %d", sig);
#else
  PetscCheck(signal(sig, *old) != SIG_ERR, PETSC_COMM_SELF, PETSC_ERR_SYS, "signal() failed to restore signal %d", sig);
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscSignalHandlerDefault - Default signal handler.

  Not Collective

  Input Parameters:
+ sig - signal value
- ptr - unused pointer

  Level: advanced

  Developer Note:
  This does not call `PetscError()`, it handles the entire error process, including possibly printing the traceback, directly

.seealso: [](sec_errors), `PetscPushSignalHandler()`
@*/
PetscErrorCode PetscSignalHandlerDefault(int sig, void *ptr)
{
  const char *SIGNAME[64];

  if (sig == SIGSEGV) PetscSignalSegvCheckPointerOrMpi();
  SIGNAME[0] = "Unknown signal";
#if !PetscDefined(MISSING_SIGABRT)
  SIGNAME[SIGABRT] = "Abort";
#endif
#if !PetscDefined(MISSING_SIGALRM)
  SIGNAME[SIGALRM] = "Alarm";
#endif
#if !PetscDefined(MISSING_SIGBUS)
  SIGNAME[SIGBUS] = "BUS: Bus Error, possibly illegal memory access";
#endif
#if !PetscDefined(MISSING_SIGCHLD)
  SIGNAME[SIGCHLD] = "CHLD";
#endif
#if !PetscDefined(MISSING_SIGCONT)
  SIGNAME[SIGCONT] = "CONT";
#endif
#if !PetscDefined(MISSING_SIGFPE)
  SIGNAME[SIGFPE] = "FPE: Floating Point Exception,probably divide by zero";
#endif
#if !PetscDefined(MISSING_SIGHUP)
  SIGNAME[SIGHUP] = "Hang up: Some other process (or the batch system) has told this process to end";
#endif
#if !PetscDefined(MISSING_SIGILL)
  SIGNAME[SIGILL] = "Illegal instruction: Likely due to memory corruption";
#endif
#if !PetscDefined(MISSING_SIGINT)
  SIGNAME[SIGINT] = "Interrupt";
#endif
#if !PetscDefined(MISSING_SIGKILL)
  SIGNAME[SIGKILL] = "Kill: Some other process (or the batch system) has told this process to end";
#endif
#if !PetscDefined(MISSING_SIGPIPE)
  SIGNAME[SIGPIPE] = "Broken Pipe: Likely while reading or writing to a socket";
#endif
#if !PetscDefined(MISSING_SIGQUIT)
  SIGNAME[SIGQUIT] = "Quit: Some other process (or the batch system) has told this process to end";
#endif
#if !PetscDefined(MISSING_SIGSEGV)
  SIGNAME[SIGSEGV] = "SEGV: Segmentation Violation, probably memory access out of range";
#endif
#if !PetscDefined(MISSING_SIGSYS)
  SIGNAME[SIGSYS] = "SYS";
#endif
#if !PetscDefined(MISSING_SIGTERM)
  SIGNAME[SIGTERM] = "Terminate: Some process (or the batch system) has told this process to end";
#endif
#if !PetscDefined(MISSING_SIGTRAP)
  SIGNAME[SIGTRAP] = "TRAP";
#endif
#if !PetscDefined(MISSING_SIGTSTP)
  SIGNAME[SIGTSTP] = "TSTP";
#endif
#if !PetscDefined(MISSING_SIGURG)
  SIGNAME[SIGURG] = "URG";
#endif
#if !PetscDefined(MISSING_SIGUSR1)
  SIGNAME[SIGUSR1] = "User 1";
#endif
#if !PetscDefined(MISSING_SIGUSR2)
  SIGNAME[SIGUSR2] = "User 2";
#endif

  signal(sig, SIG_DFL);
  (void)PetscSleep(PetscGlobalRank % 4); /* prevent some jumbling of error messages from different ranks */
  (void)(*PetscErrorPrintf)("------------------------------------------------------------------------\n");
  if (sig >= 0 && sig <= 20) (void)(*PetscErrorPrintf)("Caught signal number %d %s\n", sig, SIGNAME[sig]);
  else (void)(*PetscErrorPrintf)("Caught signal\n");

  (void)(*PetscErrorPrintf)("Try option -start_in_debugger or -on_error_attach_debugger\n");
  (void)(*PetscErrorPrintf)("or see https://petsc.org/release/faq/#valgrind and https://petsc.org/release/faq/\n");
  if (PetscDefined(HAVE_CUDA)) (void)(*PetscErrorPrintf)("or try https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html on NVIDIA CUDA systems to find memory corruption errors\n");
  if (PetscDefined(USE_DEBUG)) {
    (void)(*PetscErrorPrintf)("---------------------  Stack Frames ------------------------------------\n");
    (void)PetscStackView(PETSC_STDOUT);
  } else {
    (void)(*PetscErrorPrintf)("configure using --with-debugging=yes, recompile, link, and run \n");
    (void)(*PetscErrorPrintf)("to get more information on the crash.\n");
  }
#if !PetscDefined(MISSING_SIGBUS)
  if (sig == SIGSEGV || sig == SIGBUS) {
#else
  if (sig == SIGSEGV) {
#endif
    PetscBool debug;

    (void)PetscMallocGetDebug(&debug, NULL, NULL);
    if (debug == PETSC_TRUE) (void)PetscMallocValidate(__LINE__, PETSC_FUNCTION_NAME, __FILE__);
    else (void)(*PetscErrorPrintf)("Run with -malloc_debug to check if memory corruption is causing the crash.\n");
  }
  atexit(MyExit);
  PETSCABORT(PETSC_COMM_WORLD, PETSC_ERR_SIG);
  return PETSC_SUCCESS;
}

/*@
  PetscPushSignalHandler - Catches the usual fatal errors and
  calls a user-provided routine.

  Not Collective, No Fortran Support

  Input Parameters:
+ routine - routine to call when a signal is received, or `NULL` to restore the system default handling of the signals
- ctx     - optional context needed by the routine

  Level: developer

  Notes:
  The signals caught are `SIGBUS`, `SIGFPE`, `SIGHUP`, `SIGILL`, `SIGPIPE`, `SIGQUIT`, `SIGSEGV`, `SIGSYS`, `SIGTERM`, `SIGTRAP`, and `SIGURG`, when
  the system provides them. `SIGTERM` is not caught when PETSc uses Open MPI. If `SIGHUP` is ignored, it remains ignored.

  Each call saves the signal handlers it replaces, including handlers set directly by the application with `signal()` or `sigaction()`,
  by the loader, or by other libraries. `PetscPopSignalHandler()` restores them.

.seealso: [](sec_errors), `PetscPopSignalHandler()`, `PetscSignalHandlerDefault()`, `PetscPushErrorHandler()`
@*/
PetscErrorCode PetscPushSignalHandler(PetscErrorCode (*routine)(int, void *), PetscCtx ctx)
{
  struct SH *newsh;

  PetscFunctionBegin;
  if (!SIGNAL_CLASSID) SIGNAL_CLASSID = 19;
  PetscCheck(sh == NULL || sh->classid == SIGNAL_CLASSID, PETSC_COMM_SELF, PETSC_ERR_COR, "Signal object has been corrupted");
  PetscCall(PetscNew(&newsh));
  newsh->classid  = SIGNAL_CLASSID;
  newsh->handler  = routine;
  newsh->ctx      = ctx;
  newsh->previous = sh;
  // A nested push keeps the dispositions that other code set after the outer push, for example PetscSetFPTrap()
  newsh->installed = (PetscBool)(routine == NULL || sh == NULL || sh->handler == NULL);
  if (newsh->installed == PETSC_TRUE)
    for (size_t i = 0; i < PETSC_STATIC_ARRAY_LENGTH(PetscCaughtSignals); i++) PetscCall(PetscSignalSet_Private(PetscCaughtSignals[i], routine != NULL ? PetscSignalHandler_Private : SIG_DFL, &newsh->replaced[i]));
  sh = newsh;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  PetscPopSignalHandler - Removes the last signal handler that was pushed with `PetscPushSignalHandler()` and restores
  the signal handlers that the push replaced.

  Not Collective

  Level: developer

  Note:
  Popping the first PETSc signal handler restores the signal handlers that the application, the loader, or other libraries
  installed before PETSc, for example a Fortran runtime traceback handler. Calling this routine when no handler has been
  pushed does nothing.

.seealso: [](sec_errors), `PetscPushSignalHandler()`
@*/
PetscErrorCode PetscPopSignalHandler(void)
{
  struct SH *tmp;

  PetscFunctionBegin;
  if (sh == NULL) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCheck(sh->classid == SIGNAL_CLASSID, PETSC_COMM_SELF, PETSC_ERR_COR, "Signal object has been corrupted");
  if (sh->installed == PETSC_TRUE)
    for (size_t i = 0; i < PETSC_STATIC_ARRAY_LENGTH(PetscCaughtSignals); i++) PetscCall(PetscSignalRestore_Private(PetscCaughtSignals[i], &sh->replaced[i]));
  tmp = sh;
  sh  = sh->previous;
  PetscCall(PetscFree(tmp));
  PetscFunctionReturn(PETSC_SUCCESS);
}
