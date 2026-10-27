#include <petsc/private/snesimpl.h> /*I "petscsnes.h"  I*/

/*@
  SNESApplyNPC - Calls `SNESSolve()` on the nonlinear preconditioner for the `SNES`, see `SNESGetNPC()`

  Collective

  Input Parameters:
+ snes - the `SNES` context
. x    - input vector
- f    - $F(x)$ where $F()$ was provided by `SNESSetFunction()` or `NULL`

  Output Parameter:
. y - $x - z$, where `z` is the result computed with the nonlinear preconditioner `SNESSolve()`

  Level: developer

  Note:
  If the inner `SNESSolve()` fails, except for `SNES_DIVERGED_MAX_IT`,
  this sets the `SNESConvergedReason` of `snes` to `SNES_DIVERGED_INNER`. Callers must check the `SNESConvergedReason` of `snes`.

.seealso: [](ch_snes), `SNES`, `SNESGetNPC()`, `SNESSetNPC()`, `SNESSetFunction()`, `SNESComputeFunction()`, `SNESComputeFunctionDefaultNPC()`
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
  SNESComputeFunctionDefaultNPC - Compute the residual by applying the attached nonlinear preconditioner when one is present, otherwise use the function provided with `SNESSetFunction()`

  Collective

  Input Parameters:
+ snes - the `SNES` context
- X    - the current iterate

  Output Parameter:
. F - the residual vector produced by the nonlinear preconditioner (or the function provided with `SNESSetFunction()`), see `SNESApplyNPC()`

  Level: developer

  Notes:
  Used as the residual callback for `SNESMF` when a nonlinear preconditioner is set on the outer `SNES`, and, by `SNESSetUp()`, as the line
  search function evaluation for any `SNESType` with left preconditioning and `SNES_FUNCTION_PRECONDITIONED`, so that the
  nonlinear preconditioner is applied at each trial point of the line search.

  PETSc passes it to `MatMFFDSetFunction()` and `SNESLineSearchSetFunction()`. Users do not call it directly.

  If the nonlinear preconditioner fails, except with `SNES_DIVERGED_MAX_IT`, this calls `SNESSetFunctionDomainError()` to indicate a problem with the function evaluation.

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
  SNESGetNPCFunction - Gets the function value, and optionally its norm, from the nonlinear preconditioner after
  `SNESSolve()` has been called on it

  Collective

  Input Parameter:
. snes - the `SNES` context

  Output Parameters:
+ F     - the function value, for the function provided with `SNESSetFunction()`
- fnorm - the norm of `F`, or `NULL` if not needed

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
