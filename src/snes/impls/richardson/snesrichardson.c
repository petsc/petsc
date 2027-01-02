#include <../src/snes/impls/richardson/snesrichardsonimpl.h>

static PetscErrorCode SNESDestroy_NRichardson(SNES snes)
{
  PetscFunctionBegin;
  PetscCall(PetscFree(snes->data));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SNESSetUp_NRichardson(SNES snes)
{
  PetscFunctionBegin;
  PetscCheck(snes->npcside != PC_RIGHT, PetscObjectComm((PetscObject)snes), PETSC_ERR_ARG_WRONGSTATE, "SNESNRICHARDSON only supports left nonlinear preconditioning");
  if (snes->functype == SNES_FUNCTION_DEFAULT) snes->functype = SNES_FUNCTION_UNPRECONDITIONED;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SNESSetFromOptions_NRichardson(SNES snes, PetscOptionItems PetscOptionsObject)
{
  PetscFunctionBegin;
  PetscOptionsHeadBegin(PetscOptionsObject, "SNES Richardson options");
  PetscOptionsHeadEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Applies the nonlinear preconditioner to F, after it computes the norm of F, if not computed, and checks it for a function domain error
static PetscErrorCode SNESNRichardsonApplyNPC_Private(SNES snes, Vec X, Vec F, Vec Y, PetscReal *fnorm, PetscBool *havefnorm)
{
  PetscFunctionBegin;
  if (*havefnorm == PETSC_FALSE) {
    PetscCall(VecNorm(F, NORM_2, fnorm));
    *havefnorm = PETSC_TRUE;
    SNESCheckFunctionDomainError(snes, *fnorm);
  }
  PetscCall(SNESApplyNPC(snes, X, F, Y));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode SNESSolve_NRichardson(SNES snes)
{
  Vec       X, Y, F;
  PetscReal xnorm, fnorm = -1.0, ynorm; // -1 when not computed, see SNESNormSchedule
  PetscInt  maxits, i;
  PetscBool havefnorm; // fnorm is the norm of F

  PetscFunctionBegin;
  PetscCheck(snes->xl == NULL && snes->xu == NULL && snes->ops->computevariablebounds == NULL, PetscObjectComm((PetscObject)snes), PETSC_ERR_ARG_WRONGSTATE, "SNES solver %s does not support bounds", ((PetscObject)snes)->type_name);

  snes->reason = SNES_CONVERGED_ITERATING;

  maxits = snes->max_its;        /* maximum number of iterations */
  X      = snes->vec_sol;        /* X^n */
  Y      = snes->vec_sol_update; /* \tilde X */
  F      = snes->vec_func;       /* residual vector */

  PetscCall(PetscObjectSAWsTakeAccess((PetscObject)snes));
  snes->iter = 0;
  snes->norm = -1.0;
  PetscCall(PetscObjectSAWsGrantAccess((PetscObject)snes));

  if (snes->npc != NULL && snes->functype == SNES_FUNCTION_PRECONDITIONED) {
    PetscCall(SNESApplyNPC(snes, X, NULL, F));
    if (snes->reason != SNES_CONVERGED_ITERATING) PetscFunctionReturn(PETSC_SUCCESS);

    PetscCall(SNESNeedsFunctionNorm(snes, 0, &havefnorm));
    if (havefnorm == PETSC_TRUE) {
      PetscCall(VecNorm(F, NORM_2, &fnorm));
      SNESCheckFunctionDomainError(snes, fnorm);
    }
  } else {
    if (snes->vec_func_init_set == PETSC_FALSE) PetscCall(SNESComputeFunction(snes, X, F));
    else snes->vec_func_init_set = PETSC_FALSE;

    PetscCall(SNESNeedsFunctionNorm(snes, 0, &havefnorm));
    if (havefnorm == PETSC_TRUE) {
      PetscCall(VecNorm(F, NORM_2, &fnorm));
      SNESCheckFunctionDomainError(snes, fnorm);
    }
  }
  if (snes->npc != NULL && snes->functype == SNES_FUNCTION_UNPRECONDITIONED) {
    PetscCall(SNESNRichardsonApplyNPC_Private(snes, X, F, Y, &fnorm, &havefnorm));
    if (snes->reason != SNES_CONVERGED_ITERATING) PetscFunctionReturn(PETSC_SUCCESS);
  } else PetscCall(VecCopy(F, Y));

  PetscCall(PetscObjectSAWsTakeAccess((PetscObject)snes));
  snes->norm = fnorm;
  PetscCall(PetscObjectSAWsGrantAccess((PetscObject)snes));
  PetscCall(SNESLogConvergenceHistory(snes, fnorm, 0));

  /* test convergence */
  PetscCall(SNESConverged(snes, 0, 0.0, 0.0, fnorm));
  PetscCall(SNESMonitor(snes, 0, fnorm));
  if (snes->reason) PetscFunctionReturn(PETSC_SUCCESS);

  /* Call general purpose update function */
  PetscTryTypeMethod(snes, update, snes->iter);

  for (i = 1; i < maxits + 1; i++) {
    // most line searches need the norm of F, so compute it, and check for a domain error, if the previous iteration did not
    if (havefnorm == PETSC_FALSE) {
      PetscCall(VecNorm(F, NORM_2, &fnorm));
      SNESCheckFunctionDomainError(snes, fnorm);
    }
    PetscCall(SNESLineSearchApply(snes->linesearch, X, F, &fnorm, Y));
    if (snes->reason) break;
    if (snes->npc != NULL && snes->functype == SNES_FUNCTION_PRECONDITIONED) {
      SNESConvergedReason npcreason;

      // the last nonlinear preconditioner solve of the line search, see SNESComputeFunctionDefaultNPC(), is at the new iterate
      PetscCall(SNESGetConvergedReason(snes->npc, &npcreason));
      if (npcreason < 0 && npcreason != SNES_DIVERGED_MAX_IT) {
        snes->reason = SNES_DIVERGED_INNER;
        break;
      }
    }
    SNESCheckLineSearchFailure(snes, snes->linesearch);
    PetscCall(SNESLineSearchGetNorms(snes->linesearch, &xnorm, &fnorm, &ynorm));
    havefnorm = (PetscBool)(fnorm >= 0.0);
    if (havefnorm == PETSC_TRUE) SNESCheckFunctionDomainError(snes, fnorm);
    if (snes->nfuncs >= snes->max_funcs && snes->max_funcs >= 0) {
      snes->reason = SNES_DIVERGED_FUNCTION_COUNT;
      break;
    }

    /* Monitor convergence */
    PetscCall(PetscObjectSAWsTakeAccess((PetscObject)snes));
    snes->iter  = i;
    snes->norm  = fnorm;
    snes->xnorm = xnorm;
    snes->ynorm = ynorm;
    PetscCall(PetscObjectSAWsGrantAccess((PetscObject)snes));
    PetscCall(SNESLogConvergenceHistory(snes, snes->norm, 0));
    /* Test for convergence */
    PetscCall(SNESConverged(snes, snes->iter, xnorm, ynorm, fnorm));
    PetscCall(SNESMonitor(snes, snes->iter, snes->norm));
    if (snes->reason) break;

    /* Call general purpose update function */
    PetscTryTypeMethod(snes, update, snes->iter);

    if (snes->npc != NULL && snes->functype == SNES_FUNCTION_UNPRECONDITIONED) {
      PetscCall(SNESNRichardsonApplyNPC_Private(snes, X, F, Y, &fnorm, &havefnorm));
      if (snes->reason != SNES_CONVERGED_ITERATING) PetscFunctionReturn(PETSC_SUCCESS);
    } else PetscCall(VecCopy(F, Y)); // with SNES_FUNCTION_PRECONDITIONED, F = X - NPC(X) already, see SNESComputeFunctionDefaultNPC()
  }
  if (i == maxits + 1) {
    PetscCall(PetscInfo(snes, "Maximum number of iterations has been reached: %" PetscInt_FMT "\n", maxits));
    if (!snes->reason) snes->reason = SNES_DIVERGED_MAX_IT;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
   SNESNRICHARDSON - Richardson nonlinear solver that uses successive substitutions, also sometimes known as Picard iteration.

   Options Database Keys:
+  -snes_linesearch_type (none|bt|secant|cp|nleqerr|bisection|shell) - Line search type, see `SNESLineSearchType`
-  -snes_linesearch_damping damping                                  - Damping for the line search.

   Level: beginner

   Notes:
   If no inner nonlinear preconditioner is provided then solves $F(x) - b = 0$ using $x^{n+1} = x^{n} - \lambda
   (F(x^n) - b)$, where $\lambda$ is obtained with either `SNESLineSearchSetDamping()` or `-snes_linesearch_damping` if
   using the `none` line search type, or determined by an actual line search algorithm.
   If an inner nonlinear preconditioner is provided (either with `-npc_snes_type` or `SNESSetNPC()`), then the inner
   solver is called on the initial solution $x^n$ and the nonlinear Richardson uses $x^{n+1} = x^{n} + \lambda d^{n}$
   where $d^{n} = \hat{x}^{n} - x^{n}$ where $\hat{x}^{n}$ is the solution returned from the inner solver.

   The update, especially without inner nonlinear preconditioner, may be ill-scaled. If using the `none`
   line search, one may have to scale the update with either `SNESLineSearchSetDamping()` or `-snes_linesearch_damping`
   as mentioned above.

   This uses no derivative information provided with `SNESSetJacobian()` thus it will be much slower than Newton's method obtained with `-snes_type newtonls`

   Only supports left non-linear preconditioning.

   Supports all `SNESNormSchedule` values, see `SNESSetNormSchedule()`. With `SNES_NORM_NONE`, for example, the convergence test is not called, the line search
   skips the norm computations it does not need, and the solve stops after the maximum number of iterations with `SNES_CONVERGED_ITS`.

.seealso: [](ch_snes), `SNESCreate()`, `SNES`, `SNESSetType()`, `SNESNEWTONLS`, `SNESNEWTONTR`, `SNESNGMRES`, `SNESQN`, `SNESNCG`,
          `SNESLineSearchSetDamping()`, `SNESLineSearchType`, `SNESSetNPC()`, `SNESGetNPC()`, `SNESSetNormSchedule()`
M*/
PETSC_EXTERN PetscErrorCode SNESCreate_NRichardson(SNES snes)
{
  SNES_NRichardson *neP;
  SNESLineSearch    linesearch;

  PetscFunctionBegin;
  snes->ops->destroy        = SNESDestroy_NRichardson;
  snes->ops->setup          = SNESSetUp_NRichardson;
  snes->ops->setfromoptions = SNESSetFromOptions_NRichardson;
  snes->ops->solve          = SNESSolve_NRichardson;

  snes->usesksp = PETSC_FALSE;
  snes->usesnpc = PETSC_TRUE;

  snes->npcside = PC_LEFT;

  PetscCall(SNESGetLineSearch(snes, &linesearch));
  if (((PetscObject)linesearch)->type_name == NULL) PetscCall(SNESLineSearchSetType(linesearch, SNESLINESEARCHSECANT));

  snes->alwayscomputesfinalresidual = PETSC_TRUE;
  snes->linesearchcomputenorms      = PETSC_FALSE; // the line search may skip the final norms not needed by the SNESNormSchedule

  PetscObjectParameterSetDefault(snes, max_funcs, 30000);
  PetscObjectParameterSetDefault(snes, max_its, 10000);
  PetscObjectParameterSetDefault(snes, stol, 1e-20);

  PetscCall(PetscNew(&neP));
  snes->data = (void *)neP;
  PetscFunctionReturn(PETSC_SUCCESS);
}
