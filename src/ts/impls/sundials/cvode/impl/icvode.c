#include <petsc/private/tsimpl.h> /*I "petscts.h" I*/
EXTERN_C_BEGIN
#include <cvode/cvode.h> // prototypes for CVODE functions
#include <nvector/nvector_petsc.h>
#include <sunnonlinsol/sunnonlinsol_petscsnes.h>
EXTERN_C_END

typedef struct {
  SUNContext         sunctx;
  void              *cvode_mem;
  int                cvtype;
  PetscBool          cvodeInited;
  N_Vector           nvecx;
  Vec                xdot;
  SUNNonlinearSolver NLS;
  PetscInt           order, max_order;
  Vec                constraints;
} TS_CVode;

// Calls a PETSc function from a SUNDIALS callback and returns CV_UNRECOGNIZED_ERR to SUNDIALS on error
#define PetscCallCVodeCallback(...) \
  do { \
    PetscErrorCode ierr_sun = __VA_ARGS__; \
    if (PetscUnlikely(ierr_sun != PETSC_SUCCESS)) return ((void)PetscError(PETSC_COMM_SELF, __LINE__, PETSC_FUNCTION_NAME, __FILE__, ierr_sun, PETSC_ERROR_REPEAT, " "), CV_UNRECOGNIZED_ERR); \
  } while (0)

// Calls a SUNDIALS function that returns an object and raises a PETSc error if the object is NULL
#define PetscCallSUNDIALSMem(ret, fn, ...) \
  do { \
    ret = fn(__VA_ARGS__); \
    PetscCheck((ret) != NULL, PETSC_COMM_SELF, PETSC_ERR_LIB, "Error in SUNDIALS: " #fn " unexpected NULL returned"); \
  } while (0)

static int TSCVodeRHS_Private(PetscReal t, N_Vector x, N_Vector result, PetscCtx ptr)
{
  TS             ts = (TS)ptr;
  TSIFunctionFn *ifunction;
  DM             dm;

  PetscCallCVodeCallback(TSGetDM(ts, &dm));
  PetscCallCVodeCallback(DMTSGetIFunction(dm, &ifunction, NULL));
  if (ifunction == NULL) PetscCallCVodeCallback(TSComputeRHSFunction(ts, t, N_VGetVector_Petsc(x), N_VGetVector_Petsc(result)));
  else {
    TS_CVode *cvode = (TS_CVode *)ts->data;

    if (cvode->xdot == NULL) {
      PetscCallCVodeCallback(VecDuplicate(N_VGetVector_Petsc(x), &cvode->xdot));
      PetscCallCVodeCallback(VecZeroEntries(cvode->xdot));
    }
    // If rhsfunction is also set, this computes both parts and shifts them to the right
    PetscCallCVodeCallback(TSComputeIFunction(ts, t, N_VGetVector_Petsc(x), cvode->xdot, N_VGetVector_Petsc(result), PETSC_FALSE));
    PetscCallCVodeCallback(VecScale(N_VGetVector_Petsc(result), -1.));
  }
  return CV_SUCCESS;
}

static PetscErrorCode TSReset_CVode(TS ts)
{
  TS_CVode *cvode = (TS_CVode *)ts->data;

  PetscFunctionBegin;
  if (cvode->cvodeInited == PETSC_TRUE) {
    // SUNNonlinSol_PetscSNES() replaced the SNES function, so restore it before another TSType uses the SNES
    PetscCall(SNESSetFunction(ts->snes, NULL, SNESTSFormFunction, ts));
    PetscCallExternal(SUNNonlinSolFree, cvode->NLS);
    PetscCallExternalVoid("CVodeFree", CVodeFree(&cvode->cvode_mem));
    PetscCallExternalVoid("N_VDestroy", N_VDestroy(cvode->nvecx));
    PetscCallExternal(SUNContext_Free, &cvode->sunctx);
    cvode->NLS         = NULL;
    cvode->cvode_mem   = NULL;
    cvode->nvecx       = NULL;
    cvode->sunctx      = NULL;
    cvode->cvodeInited = PETSC_FALSE;
  }
  PetscCall(VecDestroy(&cvode->xdot));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSDestroy_CVode(TS ts)
{
  TS_CVode *cvode = (TS_CVode *)ts->data;

  PetscFunctionBegin;
  PetscCall(TSReset_CVode(ts));
  PetscCall(VecDestroy(&cvode->constraints));
  if (ts->snes != NULL) PetscCall(SNESSetUseMatrixFree(ts->snes, PETSC_FALSE, PETSC_FALSE));
  PetscCall(PetscFree(ts->data));
  PetscCall(PetscObjectComposeFunction((PetscObject)ts, "TSCVodeSetConstraints_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)ts, "TSCVodeGetConstraints_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)ts, "TSCVodeSetOrder_C", NULL));
  PetscCall(PetscObjectComposeFunction((PetscObject)ts, "TSCVodeGetOrder_C", NULL));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// CVODE accepts new tolerances only before the first step after CVodeInit() or CVodeReInit()
static PetscErrorCode TSCVodeSetTolerances_Private(TS ts)
{
  TS_CVode *cvode = (TS_CVode *)ts->data;

  PetscFunctionBegin;
  PetscCheck(ts->vrtol == NULL, PetscObjectComm((PetscObject)ts), PETSC_ERR_SUP, "CVODE does not support a vector relative tolerance");
  if (ts->vatol != NULL) {
    N_Vector cv_atol;

    PetscCallSUNDIALSMem(cv_atol, N_VMake_Petsc, ts->vatol, cvode->sunctx);
    PetscCallExternal(CVodeSVtolerances, cvode->cvode_mem, ts->rtol, cv_atol);
    PetscCallExternalVoid("N_VDestroy", N_VDestroy(cv_atol));
  } else PetscCallExternal(CVodeSStolerances, cvode->cvode_mem, ts->rtol, ts->atol);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSSetUp_CVode(TS ts)
{
  TS_CVode *cvode = (TS_CVode *)ts->data;
  SNES      snes;
  PetscBool hasmass;

  PetscFunctionBegin;
  PetscCheck(ts->problem_type != TS_LINEAR, PetscObjectComm((PetscObject)ts), PETSC_ERR_SUP, "TSType %s does not support TS_LINEAR problems. Call TSSetProblemType(ts, TS_NONLINEAR)", ((PetscObject)ts)->type_name);
  PetscCall(TSHasMassMatrix(ts, &hasmass));
  PetscCheck(hasmass == PETSC_FALSE, PetscObjectComm((PetscObject)ts), PETSC_ERR_SUP, "TSType %s does not support a mass matrix set with TSSetMassMatrix()", ((PetscObject)ts)->type_name);
  PetscCall(TSGetSNES(ts, &snes));
  PetscCallExternal(SUNContext_Create, PetscObjectComm((PetscObject)ts), &cvode->sunctx);
  PetscCallSUNDIALSMem(cvode->cvode_mem, CVodeCreate, cvode->cvtype, cvode->sunctx);
  PetscCallSUNDIALSMem(cvode->nvecx, N_VMake_Petsc, ts->vec_sol, cvode->sunctx);
  PetscCallSUNDIALSMem(cvode->NLS, SUNNonlinSol_PetscSNES, cvode->nvecx, ts->snes, cvode->sunctx);
  PetscCallExternal(CVodeInit, cvode->cvode_mem, TSCVodeRHS_Private, ts->ptime, cvode->nvecx);
  cvode->cvodeInited = PETSC_TRUE;
  PetscCallExternal(CVodeSetUserData, cvode->cvode_mem, (void *)ts);
  PetscCall(TSCVodeSetTolerances_Private(ts));
  PetscCallExternal(CVodeSetMaxOrd, cvode->cvode_mem, cvode->order);
  if (cvode->constraints != NULL) {
    N_Vector cv_constraints;

    PetscCallSUNDIALSMem(cv_constraints, N_VMake_Petsc, cvode->constraints, cvode->sunctx);
    PetscCallExternal(CVodeSetConstraints, cvode->cvode_mem, cv_constraints);
    PetscCallExternalVoid("N_VDestroy", N_VDestroy(cv_constraints));
  }
  PetscCallExternal(CVodeSetNonlinearSolver, cvode->cvode_mem, cvode->NLS);

  PetscCall(SNESSetFromOptions(snes));
  PetscCallExternal(CVodeSetMaxNumSteps, cvode->cvode_mem, (long int)ts->max_steps);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSStep_CVode(TS ts)
{
  TS_CVode *cvode = (TS_CVode *)ts->data;
  PetscReal oldt = ts->ptime, t = ts->ptime;
  PetscInt  lits0, lits1, nits;
  long int  nits0, nits1;
  int       err;
  KSP       ksp;

  PetscFunctionBegin;
  PetscCheck(ts->eval_times == NULL, PetscObjectComm((PetscObject)ts), PETSC_ERR_SUP, "TSType %s does not support evaluation times set with TSSetEvaluationTimes() or TSSetTimeSpan()", ((PetscObject)ts)->type_name);
  // TSSetEventHandler() can be called after TSSetUp(), so check here
  PetscCheck(ts->event == NULL, PetscObjectComm((PetscObject)ts), PETSC_ERR_SUP, "TSType %s does not support event handling with TSSetEventHandler()", ((PetscObject)ts)->type_name);
  // Restart CVODE when TS requests it, for example at the start of a solve, or when the solution vector changes
  if (ts->steprestart == PETSC_TRUE || N_VGetVector_Petsc(cvode->nvecx) != ts->vec_sol) {
    if (N_VGetVector_Petsc(cvode->nvecx) != ts->vec_sol) {
      PetscCallExternalVoid("N_VDestroy", N_VDestroy(cvode->nvecx));
      PetscCallSUNDIALSMem(cvode->nvecx, N_VMake_Petsc, ts->vec_sol, cvode->sunctx);
    }
    PetscCallExternal(CVodeReInit, cvode->cvode_mem, ts->ptime, cvode->nvecx);
    PetscCallExternal(CVodeSetInitStep, cvode->cvode_mem, ts->time_step);
    // Pass tolerances that TSSetTolerances() changed after TSSetUp()
    PetscCall(TSCVodeSetTolerances_Private(ts));
  }
  // CVODE clears the stop time once it reaches it, so set it again for each step
  if (ts->exact_final_time == TS_EXACTFINALTIME_INTERPOLATE || ts->exact_final_time == TS_EXACTFINALTIME_MATCHSTEP) PetscCallExternal(CVodeSetStopTime, cvode->cvode_mem, ts->max_time);
  PetscCallExternal(CVodeGetNumNonlinSolvIters, cvode->cvode_mem, &nits0);
  // CVODE can call SNESSolve() several times in one step, so count the KSP iterations of all the solves
  PetscCall(SNESGetKSP(ts->snes, &ksp));
  PetscCall(KSPGetTotalIterations(ksp, &lits0));
  err = CVode(cvode->cvode_mem, ts->max_time, cvode->nvecx, &t, CV_ONE_STEP);
  switch (err) {
  case CV_SUCCESS:
    break;
  case CV_TSTOP_RETURN:
    PetscCall(PetscInfo(ts, "SUNDIALS CVode() returned with CV_TSTOP_RETURN indicating it exactly reached the final requested time\n"));
    break;
  case CV_ILL_INPUT:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_ILL_INPUT");
    break;
  case CV_TOO_CLOSE:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_TOO_CLOSE");
    break;
  case CV_TOO_MUCH_WORK: {
    long int  nsteps;
    PetscReal tcur;

    PetscCallExternal(CVodeGetNumSteps, cvode->cvode_mem, &nsteps);
    PetscCallExternal(CVodeGetCurrentTime, cvode->cvode_mem, &tcur);
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_TOO_MUCH_WORK. At t=%g, nsteps %ld exceeds maxstep %" PetscInt_FMT ". Increase '-ts_max_steps <>' or modify TSSetMaxSteps()", (double)tcur, nsteps, ts->max_steps);
  } break;
  case CV_TOO_MUCH_ACC:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_TOO_MUCH_ACC");
    break;
  case CV_ERR_FAILURE:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_ERR_FAILURE");
    break;
  case CV_CONV_FAILURE:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_CONV_FAILURE");
    break;
  case CV_LINIT_FAIL:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_LINIT_FAIL");
    break;
  case CV_LSETUP_FAIL:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_LSETUP_FAIL");
    break;
  case CV_LSOLVE_FAIL:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_LSOLVE_FAIL");
    break;
  case CV_RHSFUNC_FAIL:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_RHSFUNC_FAIL");
    break;
  case CV_FIRST_RHSFUNC_ERR:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_FIRST_RHSFUNC_ERR");
    break;
  case CV_REPTD_RHSFUNC_ERR:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_REPTD_RHSFUNC_ERR");
    break;
  case CV_UNREC_RHSFUNC_ERR:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_UNREC_RHSFUNC_ERR");
    break;
  case CV_RTFUNC_FAIL:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, CV_RTFUNC_FAIL");
    break;
  default:
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB, "CVode() fails, return flag %d", err);
  }
  PetscCallExternal(CVodeGetNumNonlinSolvIters, cvode->cvode_mem, &nits1);
  PetscCall(KSPGetTotalIterations(ksp, &lits1));
  PetscCall(PetscIntCast(nits1 - nits0, &nits));
  ts->snes_its += nits;
  ts->ksp_its += lits1 - lits0;
  ts->ptime     = t;
  ts->time_step = t - oldt;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSCVodeSetOrder_CVode(TS ts, PetscInt order)
{
  TS_CVode *cvode = (TS_CVode *)ts->data;

  PetscFunctionBegin;
  if (order == cvode->order) PetscFunctionReturn(PETSC_SUCCESS);
  PetscCheck(order >= 1, PetscObjectComm((PetscObject)ts), PETSC_ERR_ARG_OUTOFRANGE, "Order %" PetscInt_FMT " must be at least 1", order);
  PetscCheck(order <= cvode->max_order, PetscObjectComm((PetscObject)ts), PETSC_ERR_ARG_OUTOFRANGE, "Order %" PetscInt_FMT " not implemented for TSType %s", order, ((PetscObject)ts)->type_name);
  cvode->order = order;
  if (cvode->cvodeInited == PETSC_TRUE) PetscCallExternal(CVodeSetMaxOrd, cvode->cvode_mem, order);
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSCVodeGetOrder_CVode(TS ts, PetscInt *order)
{
  TS_CVode *cvode = (TS_CVode *)ts->data;

  PetscFunctionBegin;
  *order = cvode->order;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSSetFromOptions_CVode(TS ts, PetscOptionItems PetscOptionsObject)
{
  TS_CVode *cvode = (TS_CVode *)ts->data;
  PetscBool flg;
  PetscInt  order;

  PetscFunctionBegin;
  PetscOptionsHeadBegin(PetscOptionsObject, "CVODE ODE solver options");
  PetscCall(PetscOptionsBoundedInt("-ts_cvode_order", "Maximum order of the CVODE method", "TSCVodeSetOrder", cvode->order, &order, &flg, 1));
  if (flg == PETSC_TRUE) PetscCall(TSCVodeSetOrder(ts, order));
  PetscOptionsHeadEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSView_CVode(TS ts, PetscViewer viewer)
{
  TS_CVode *cvode = (TS_CVode *)ts->data;
  PetscBool isascii;

  PetscFunctionBegin;
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
  if (isascii == PETSC_TRUE) PetscCall(PetscViewerASCIIPrintf(viewer, "  Order=%" PetscInt_FMT "\n", cvode->order));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSCVodeSetConstraints_CVode(TS ts, Vec constraints)
{
  TS_CVode *cvode = (TS_CVode *)ts->data;

  PetscFunctionBegin;
  if (cvode->cvodeInited == PETSC_TRUE) {
    N_Vector cv_constraints;

    PetscCallSUNDIALSMem(cv_constraints, N_VMake_Petsc, constraints, cvode->sunctx);
    PetscCallExternal(CVodeSetConstraints, cvode->cvode_mem, cv_constraints);
    PetscCallExternalVoid("N_VDestroy", N_VDestroy(cv_constraints));
  }
  PetscCall(PetscObjectReference((PetscObject)constraints));
  PetscCall(VecDestroy(&cvode->constraints));
  cvode->constraints = constraints;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSCVodeGetConstraints_CVode(TS ts, Vec *constraints)
{
  TS_CVode *cvode = (TS_CVode *)ts->data;

  PetscFunctionBegin;
  *constraints = cvode->constraints;
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode TSCreate_CVode(TS ts, int cvtype)
{
  TS_CVode *cvode;
  SNES      snes;

  PetscFunctionBegin;
  PetscCall(PetscNew(&cvode));
  ts->data                = (void *)cvode;
  ts->usessnes            = PETSC_TRUE;
  ts->default_adapt_type  = TSADAPTNONE;
  ts->ops->setup          = TSSetUp_CVode;
  ts->ops->step           = TSStep_CVode;
  ts->ops->view           = TSView_CVode;
  ts->ops->setfromoptions = TSSetFromOptions_CVode;
  ts->ops->reset          = TSReset_CVode;
  ts->ops->destroy        = TSDestroy_CVode;
  PetscCall(PetscObjectComposeFunction((PetscObject)ts, "TSCVodeSetConstraints_C", TSCVodeSetConstraints_CVode));
  PetscCall(PetscObjectComposeFunction((PetscObject)ts, "TSCVodeGetConstraints_C", TSCVodeGetConstraints_CVode));
  PetscCall(PetscObjectComposeFunction((PetscObject)ts, "TSCVodeSetOrder_C", TSCVodeSetOrder_CVode));
  PetscCall(PetscObjectComposeFunction((PetscObject)ts, "TSCVodeGetOrder_C", TSCVodeGetOrder_CVode));
  cvode->cvtype = cvtype;
  // CVODE supplies no Jacobian, so SNES uses a matrix-free Jacobian with PCNONE as the default PC
  PetscCall(TSGetSNES(ts, &snes));
  PetscCall(SNESSetUseMatrixFree(snes, PETSC_FALSE, PETSC_TRUE));
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
  TSCVODEBDF - Provides access to the SUNDIALS CVODE BDF integrators

  Options Database Key:
. -ts_cvode_order order - maximum order of the BDF method

  Level: beginner

  Notes:
  If used in conjunction with `TSSetIFunction()`, the function provided must be of the form $U_t - F(U,t)$. That is, it cannot be a DAE
  or have a mass matrix.

  It does not support `TS_LINEAR` problems, event handling with `TSSetEventHandler()`, evaluation times set with `TSSetEvaluationTimes()`,
  or a vector relative tolerance set with `TSSetTolerances()`.

  The `SNES` always uses a matrix-free Jacobian, as with `-snes_mf`, so the default `PC` is `PCNONE`.

  The default maximum order is 5.

  PETSc must be configured with the option `--download-sundials` to access these integrators.

.seealso: [](ch_ts), [](sec_sundials), `TS`, `TSCreate()`, `TSSetType()`, `TSType`, `TSBDFSetOrder()`, `TSCVODEADAMS`,
          `TSCVodeSetConstraints()`, `TSCVodeGetConstraints()`, `TSCVodeSetOrder()`, `TSCVodeGetOrder()`
M*/
static PetscErrorCode TSCreate_CVODEBDF(TS ts)
{
  TS_CVode *cvode;

  PetscFunctionBegin;
  PetscCall(TSCreate_CVode(ts, CV_BDF));
  cvode            = (TS_CVode *)ts->data;
  cvode->order     = 5;
  cvode->max_order = 5;
  PetscFunctionReturn(PETSC_SUCCESS);
}

/*MC
  TSCVODEADAMS - Provides access to the SUNDIALS CVODE Adams integrators

  Options Database Key:
. -ts_cvode_order order - maximum order of the Adams method

  Level: beginner

  Notes:
  If used in conjunction with `TSSetIFunction()`, the function provided must be of the form $U_t - F(U,t)$. That is, it cannot be a DAE
  or have a mass matrix.

  It does not support `TS_LINEAR` problems, event handling with `TSSetEventHandler()`, evaluation times set with `TSSetEvaluationTimes()`,
  or a vector relative tolerance set with `TSSetTolerances()`.

  The `SNES` always uses a matrix-free Jacobian, as with `-snes_mf`, so the default `PC` is `PCNONE`.

  The default maximum order is 12.

  PETSc must be configured with the option `--download-sundials` to access these integrators.

.seealso: [](ch_ts), [](sec_sundials), `TS`, `TSCreate()`, `TSSetType()`, `TSType`, `TSBDFSetOrder()`, `TSCVODEBDF`,
          `TSCVodeSetConstraints()`, `TSCVodeGetConstraints()`, `TSCVodeSetOrder()`, `TSCVodeGetOrder()`
M*/
static PetscErrorCode TSCreate_CVODEADAMS(TS ts)
{
  TS_CVode *cvode;

  PetscFunctionBegin;
  PetscCall(TSCreate_CVode(ts, CV_ADAMS));
  cvode            = (TS_CVode *)ts->data;
  cvode->order     = 12;
  cvode->max_order = 12;
  PetscFunctionReturn(PETSC_SUCCESS);
}

// PETSc calls this function when it loads libpetscsundials as a dynamic library
PETSC_EXTERN PetscErrorCode PetscDLLibraryRegister_petscsundials(void)
{
  PetscFunctionBegin;
  PetscCall(TSRegister(TSCVODEBDF, TSCreate_CVODEBDF));
  PetscCall(TSRegister(TSCVODEADAMS, TSCreate_CVODEADAMS));
  PetscFunctionReturn(PETSC_SUCCESS);
}
