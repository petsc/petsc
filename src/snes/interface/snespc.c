#include <petsc/private/snesimpl.h> /*I "petscsnes.h"  I*/

/*@
  SNESApplyNPC - Calls `SNESSolve()` on the preconditioner for the `SNES`

  Collective

  Input Parameters:
+ snes - the `SNES` context
. x    - input vector
- f    - optional; the function evaluation on `x`

  Output Parameter:
. y - function vector, as set by `SNESSetFunction()`

  Level: developer

  Note:
  If the inner `SNESSolve()` fails, except for `SNES_DIVERGED_MAX_IT`,
  this sets the `SNESConvergedReason` of `snes` to `SNES_DIVERGED_INNER`. Callers must check the `SNESConvergedReason` of `snes`.

.seealso: [](ch_snes), `SNES`, `SNESGetNPC()`, `SNESSetNPC()`, `SNESComputeFunction()`
@*/
PetscErrorCode SNESApplyNPC(SNES snes, Vec x, Vec f, Vec y)
{
  SNESConvergedReason reason;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(snes, SNES_CLASSID, 1);
  PetscValidHeaderSpecific(x, VEC_CLASSID, 2);
  PetscValidHeaderSpecific(y, VEC_CLASSID, 4);
  PetscCheckSameComm(snes, 1, x, 2);
  PetscCheckSameComm(snes, 1, y, 4);
  PetscCall(VecValidValues_Internal(x, 2, PETSC_TRUE));
  PetscCheck(snes->npc != NULL, PetscObjectComm((PetscObject)snes), PETSC_ERR_SUP, "Nonlinear preconditioner was not set for the SNES argument");
  if (f != NULL) PetscCall(SNESSetInitialFunction(snes->npc, f));
  PetscCall(VecCopy(x, y));
  PetscCall(PetscLogEventBegin(SNES_NPCSolve, snes->npc, x, y, 0));
  PetscCall(SNESSolve(snes->npc, snes->vec_rhs, y));
  PetscCall(PetscLogEventEnd(SNES_NPCSolve, snes->npc, x, y, 0));
  PetscCall(VecAYPX(y, -1.0, x));
  PetscCall(SNESGetConvergedReason(snes->npc, &reason));
  if (reason < 0 && reason != SNES_DIVERGED_MAX_IT) snes->reason = SNES_DIVERGED_INNER;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  SNESComputeFunctionDefaultNPC - Compute the residual by applying the attached nonlinear preconditioner when one is present, otherwise defer to `SNESComputeFunction()`

  Collective

  Input Parameters:
+ snes - the `SNES` context
- X    - the current iterate

  Output Parameter:
. F - the residual vector produced by the nonlinear preconditioner (or the standard function evaluation)

  Level: developer

  Note:
  Used as the residual callback for `SNESMF` when a nonlinear preconditioner is set on the outer `SNES`.

.seealso: [](ch_snes), `SNES`, `SNESSetNPC()`, `SNESApplyNPC()`, `SNESComputeFunction()`, `SNESGetNPCFunction()`
@*/
PetscErrorCode SNESComputeFunctionDefaultNPC(SNES snes, Vec X, Vec F)
{
  /* This is to be used as an argument to SNESMF -- NOT as a "function" */
  SNESConvergedReason reason;

  PetscFunctionBegin;
  if (snes->npc != NULL) {
    SNESConvergedReason outer_reason = snes->reason;

    snes->functiondomainerror = PETSC_FALSE;
    PetscCall(SNESApplyNPC(snes, X, NULL, F));
    snes->reason = outer_reason; // a failed trial point is a domain error, not a failure of the outer solve
    PetscCall(SNESGetConvergedReason(snes->npc, &reason));
    if (reason < 0 && reason != SNES_DIVERGED_MAX_IT) PetscCall(SNESSetFunctionDomainError(snes));
    PetscCall(VecFlag(F, snes->functiondomainerror));
  } else PetscCall(SNESComputeFunction(snes, X, F));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*@
  SNESGetNPCFunction - Gets the current function value (for the callback function provided by `SNESSetFunction()`,
  and its norm from a nonlinear preconditioner after `SNESSolve()` has been called on that `SNES`

  Collective

  Input Parameter:
. snes - the `SNES` context

  Output Parameters:
+ F     - function vector
- fnorm - the norm of `F`

  Level: developer

.seealso: [](ch_snes), `SNES`, `SNESGetNPC()`, `SNESSetNPC()`, `SNESComputeFunction()`, `SNESApplyNPC()`, `SNESSolve()`
@*/
PetscErrorCode SNESGetNPCFunction(SNES snes, Vec F, PetscReal *fnorm)
{
  PCSide           npcside;
  SNESFunctionType functype;
  SNESNormSchedule normschedule;
  Vec              FPC, XPC;

  PetscFunctionBegin;
  PetscValidHeaderSpecific(snes, SNES_CLASSID, 1);
  if (fnorm != NULL) PetscAssertPointer(fnorm, 3);
  PetscCheck(snes->npc != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "No nonlinear preconditioner set");
  PetscCall(SNESGetNPCSide(snes->npc, &npcside));
  PetscCall(SNESGetFunctionType(snes->npc, &functype));
  PetscCall(SNESGetNormSchedule(snes->npc, &normschedule));

  /* check if the function is valid based upon how the inner solver is preconditioned */
  if (normschedule != SNES_NORM_NONE && normschedule != SNES_NORM_INITIAL_ONLY && (npcside == PC_RIGHT || functype == SNES_FUNCTION_UNPRECONDITIONED)) {
    PetscCall(SNESGetFunction(snes->npc, &FPC, NULL, NULL));
    PetscCheck(FPC != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Nonlinear preconditioner has no function");
    if (fnorm != NULL) PetscCall(VecNorm(FPC, NORM_2, fnorm));
    PetscCall(VecCopy(FPC, F));
  } else {
    PetscCall(SNESGetSolution(snes->npc, &XPC));
    PetscCheck(XPC != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Nonlinear preconditioner has no solution");
    PetscCall(SNESComputeFunction(snes->npc, XPC, F));
    if (fnorm != NULL) PetscCall(VecNorm(F, NORM_2, fnorm));
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}
