static char help[] = "Tests that PetscPopSignalHandler() restores the signal handlers replaced by PetscPushSignalHandler().\n\n";

#include <petscsys.h>
#include <signal.h>

typedef void (*SignalFn)(int sig);

static volatile sig_atomic_t appCaught = 0;

static void AppHandler(int sig)
{
  appCaught = sig;
}

static PetscErrorCode PushedHandler(int sig, PetscCtx ctx)
{
  PetscFunctionBeginUser;
  *(int *)ctx = sig;
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Return the handler currently installed for sig
static SignalFn CurrentHandler(int sig)
{
  SignalFn handler = signal(sig, SIG_DFL);

  (void)signal(sig, handler);
  return handler;
}

int main(int argc, char *args[])
{
  SignalFn  petscHandler, savedHandler;
  int       caught = 0;
  PetscBool trapKept;

  PetscFunctionBeginUser;
  (void)signal(SIGURG, AppHandler);
  PetscCall(PetscInitialize(&argc, &args, NULL, help));
  petscHandler = CurrentHandler(SIGURG);
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "PetscInitialize() replaced application handler: %s\n", petscHandler != AppHandler ? "yes" : "no"));

  PetscCall(PetscPushSignalHandler(PushedHandler, &caught));
  (void)raise(SIGURG);
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "Pushed handler caught signal: %s\n", caught == SIGURG ? "yes" : "no"));

  PetscCall(PetscPopSignalHandler());
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "Pop restored PETSc handler: %s\n", CurrentHandler(SIGURG) == petscHandler ? "yes" : "no"));

  // Imitate the PetscSetFPTrap() handler without enabling hardware traps, which many AArch64 processors lack
  savedHandler = signal(SIGFPE, AppHandler);
  PetscCall(PetscPushSignalHandler(PushedHandler, &caught));
  trapKept = (PetscBool)(CurrentHandler(SIGFPE) == AppHandler);
  PetscCall(PetscPopSignalHandler());
  trapKept = (PetscBool)(trapKept == PETSC_TRUE && CurrentHandler(SIGFPE) == AppHandler);
  (void)signal(SIGFPE, savedHandler);
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "Nested push and pop kept floating point trap handler: %s\n", trapKept == PETSC_TRUE ? "yes" : "no"));

  PetscCall(PetscPopSignalHandler());
  (void)raise(SIGURG);
  PetscCall(PetscPrintf(PETSC_COMM_SELF, "Pop restored application handler: %s\n", appCaught == SIGURG ? "yes" : "no"));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

   build:
     requires: !defined(PETSC_MISSING_SIGURG)

   test:

TEST*/
