static char help[] = "Illustrates use of the preconditioner ASM.\n\
The Additive Schwarz Method for solving a linear system in parallel with KSP.  The\n\
code indicates the procedure for setting user-defined subdomains.  Input\n\
parameters include:\n\
  -user_set_subdomain_solvers:  User explicitly sets subdomain solvers\n\
  -user_set_subdomains:  Activate user-defined subdomains\n\n";

/*
   Note:  This example focuses on setting the subdomains for the ASM
   preconditioner for a problem on a 2D rectangular grid.  See ex1.c
   and ex2.c for more detailed comments on the basic usage of KSP
   (including working with matrices and vectors).

   The ASM preconditioner is fully parallel, but currently the routine
   PCASMCreateSubdomains2D(), which is used in this example to demonstrate
   user-defined subdomains (activated via -user_set_subdomains), is
   uniprocessor only.

   This matrix in this linear system arises from the discretized Laplacian,
   and thus is not very interesting in terms of experimenting with variants
   of the ASM preconditioner.
*/

/*
  Include "petscksp.h" so that we can use KSP solvers.  Note that this file
  automatically includes:
     petscsys.h - base PETSc routines   petscvec.h - vectors
     petscmat.h - matrices
     petscis.h  - index sets
     petscpc.h  - preconditioners
*/
#include <petscksp.h>

int main(int argc, char **args)
{
  Vec         x, b, u;        /* approx solution, RHS, exact solution */
  Mat         A;              /* linear system matrix */
  KSP         ksp;            /* linear solver context */
  PC          pc;             /* PC context */
  IS         *is, *is_local;  /* array of index sets that define the subdomains */
  PetscInt    overlap = 1;    /* width of subdomain overlap */
  PetscInt    Nsub;           /* number of subdomains */
  PetscInt    m = 15, n = 17; /* mesh dimensions in x- and y- directions */
  PetscInt    M = 2, N = 1;   /* number of subdomains in x- and y- directions */
  PetscInt    i, j, Ii, J, Istart, Iend;
  PetscMPIInt size;
  PetscBool   flg;
  PetscBool   user_subdomains = PETSC_FALSE;
  PCASMType   asmtype;
  PetscScalar v, one = 1.0;
  PetscReal   e;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &args, NULL, help));
  PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-m", &m, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-Mdomains", &M, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-Ndomains", &N, NULL));
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-overlap", &overlap, NULL));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-user_set_subdomains", &user_subdomains, NULL));

  /* -------------------------------------------------------------------
         Compute the matrix and right-hand-side vector that define
         the linear system, Ax = b.
     ------------------------------------------------------------------- */

  /*
     Assemble the matrix for the five point stencil, YET AGAIN
  */
  PetscCall(MatCreate(PETSC_COMM_WORLD, &A));
  PetscCall(MatSetSizes(A, PETSC_DECIDE, PETSC_DECIDE, m * n, m * n));
  PetscCall(MatSetFromOptions(A));
  PetscCall(MatSetUp(A));
  PetscCall(MatGetOwnershipRange(A, &Istart, &Iend));
  for (Ii = Istart; Ii < Iend; Ii++) {
    v = -1.0;
    i = Ii / n;
    j = Ii - i * n;
    if (i > 0) {
      J = Ii - n;
      PetscCall(MatSetValues(A, 1, &Ii, 1, &J, &v, INSERT_VALUES));
    }
    if (i < m - 1) {
      J = Ii + n;
      PetscCall(MatSetValues(A, 1, &Ii, 1, &J, &v, INSERT_VALUES));
    }
    if (j > 0) {
      J = Ii - 1;
      PetscCall(MatSetValues(A, 1, &Ii, 1, &J, &v, INSERT_VALUES));
    }
    if (j < n - 1) {
      J = Ii + 1;
      PetscCall(MatSetValues(A, 1, &Ii, 1, &J, &v, INSERT_VALUES));
    }
    v = 4.0;
    PetscCall(MatSetValues(A, 1, &Ii, 1, &Ii, &v, INSERT_VALUES));
  }
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));

  /*
     Create and set vectors
  */
  PetscCall(MatCreateVecs(A, &u, &b));
  PetscCall(VecDuplicate(u, &x));
  PetscCall(VecSet(u, one));
  PetscCall(MatMult(A, u, b));

  /*
     Create linear solver context
  */
  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));

  /*
     Set operators. Here the matrix that defines the linear system
     also serves as the matrix from which the preconditioner is constructed.
  */
  PetscCall(KSPSetOperators(ksp, A, A));

  /*
     Set the default preconditioner for this program to be ASM
  */
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCSetType(pc, PCASM));

  /* -------------------------------------------------------------------
                  Define the problem decomposition
     ------------------------------------------------------------------- */

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
       Basic method, should be sufficient for the needs of many users.
     - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

     Set the overlap, using the default PETSc decomposition via
         PCASMSetOverlap(pc,overlap);
     Could instead use the option -pc_asm_overlap <ovl>

     Set the total number of blocks via -pc_asm_blocks <blks>
     Note:  The ASM default is to use 1 block per processor.  To
     experiment on a single processor with various overlaps, you
     must specify use of multiple blocks!
  */

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
       More advanced method, setting user-defined subdomains
     - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

     Firstly, create index sets that define the subdomains.  The utility
     routine PCASMCreateSubdomains2D() is a simple example (that currently
     supports 1 processor only!).  More generally, the user should write
     a custom routine for a particular problem geometry.

     Then call either PCASMSetLocalSubdomains() or PCASMSetTotalSubdomains()
     to set the subdomains for the ASM preconditioner.
  */

  if (user_subdomains == PETSC_FALSE) { /* basic version */
    PetscCall(PCASMSetOverlap(pc, overlap));
  } else { /* advanced version */
    PetscCheck(size == 1, PETSC_COMM_WORLD, PETSC_ERR_SUP, "PCASMCreateSubdomains2D() is currently a uniprocessor routine only!");
    PetscCall(PCASMCreateSubdomains2D(m, n, M, N, 1, overlap, &Nsub, &is, &is_local));
    PetscCall(PCASMSetLocalSubdomains(pc, Nsub, is, is_local));
    flg = PETSC_FALSE;
    PetscCall(PetscOptionsGetBool(NULL, NULL, "-subdomain_view", &flg, NULL));
    if (flg == PETSC_TRUE) {
      PetscCall(PetscPrintf(PETSC_COMM_SELF, "Nmesh points: %" PetscInt_FMT " x %" PetscInt_FMT "; subdomain partition: %" PetscInt_FMT " x %" PetscInt_FMT "; overlap: %" PetscInt_FMT "; Nsub: %" PetscInt_FMT "\n", m, n, M, N, overlap, Nsub));
      PetscCall(PetscPrintf(PETSC_COMM_SELF, "IS:\n"));
      for (i = 0; i < Nsub; i++) {
        PetscCall(PetscPrintf(PETSC_COMM_SELF, "  IS[%" PetscInt_FMT "]\n", i));
        PetscCall(ISView(is[i], PETSC_VIEWER_STDOUT_SELF));
      }
      PetscCall(PetscPrintf(PETSC_COMM_SELF, "IS_local:\n"));
      for (i = 0; i < Nsub; i++) {
        PetscCall(PetscPrintf(PETSC_COMM_SELF, "  IS_local[%" PetscInt_FMT "]\n", i));
        PetscCall(ISView(is_local[i], PETSC_VIEWER_STDOUT_SELF));
      }
    }
  }

  /* -------------------------------------------------------------------
                Set the linear solvers for the subblocks
     ------------------------------------------------------------------- */

  /* - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
       Basic method, should be sufficient for the needs of most users.
     - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

     By default, the ASM preconditioner uses the same solver on each
     block of the problem.  To set the same solver options on all blocks,
     use the prefix -sub before the usual PC and KSP options, e.g.,
          -sub_pc_type <pc> -sub_ksp_type <ksp> -sub_ksp_rtol 1.e-4

     - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        Advanced method, setting different solvers for various blocks.
     - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

     Note that each block's KSP context is completely independent of
     the others, and the full range of uniprocessor KSP options is
     available for each block.

     - Use PCASMGetSubKSP() to extract the array of KSP contexts for
       the local blocks.
     - See ex7.c for a simple example of setting different linear solvers
       for the individual blocks for the block Jacobi method (which is
       equivalent to the ASM method with zero overlap).
  */

  flg = PETSC_FALSE;
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-user_set_subdomain_solvers", &flg, NULL));
  if (flg == PETSC_TRUE) {
    KSP      *subksp;        /* array of KSP contexts for local subblocks */
    PetscInt  nlocal, first; /* number of local subblocks, first local subblock */
    PC        subpc;         /* PC context for subblock */
    PetscBool isasm;

    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "User explicitly sets subdomain solvers.\n"));

    /*
       Set runtime options
    */
    PetscCall(KSPSetFromOptions(ksp));

    /*
       Flag an error if PCTYPE is changed from the runtime options
     */
    PetscCall(PetscObjectTypeCompare((PetscObject)pc, PCASM, &isasm));
    PetscCheck(isasm == PETSC_TRUE, PETSC_COMM_WORLD, PETSC_ERR_SUP, "Cannot Change the PCTYPE when manually changing the subdomain solver settings");

    /*
       Call KSPSetUp() to set the block Jacobi data structures (including
       creation of an internal KSP context for each block).

       Note: KSPSetUp() MUST be called before PCASMGetSubKSP().
    */
    PetscCall(KSPSetUp(ksp));

    /*
       Extract the array of KSP contexts for the local blocks
    */
    PetscCall(PCASMGetSubKSP(pc, &nlocal, &first, &subksp));

    /*
       Loop over the local blocks, setting various KSP options
       for each block.
    */
    for (i = 0; i < nlocal; i++) {
      PetscCall(KSPGetPC(subksp[i], &subpc));
      PetscCall(PCSetType(subpc, PCILU));
      PetscCall(KSPSetType(subksp[i], KSPGMRES));
      PetscCall(KSPSetTolerances(subksp[i], 1.e-7, PETSC_CURRENT, PETSC_CURRENT, PETSC_CURRENT));
    }
  } else {
    /*
       Set runtime options
    */
    PetscCall(KSPSetFromOptions(ksp));
  }

  /*
     PC_ASM_WEIGHTED scales each subdomain correction by user-supplied diagonal weights, so
     unlike the other PCASMType values it cannot be selected from the options database alone.
     The weights follow the overlapping subdomain ordering, which is only final after setup,
     hence the KSPSetUp() below. Unit weights reproduce PC_ASM_BASIC exactly.
  */
  PetscCall(PetscObjectTypeCompare((PetscObject)pc, PCASM, &flg));
  if (flg == PETSC_TRUE) PetscCall(PCASMGetType(pc, &asmtype));
  if (flg == PETSC_TRUE && asmtype == PC_ASM_WEIGHTED) {
    Mat     *submat;
    Vec     *scaling, *stored;
    PetscInt nsub, nstored;

    PetscCall(KSPSetUp(ksp));

    /* the PC is set up but no weights have been supplied, so the getter must report an empty array */
    PetscCall(PCASMWeightedGetScaling(pc, &nstored, &stored));
    PetscCheck(!nstored && stored == NULL, PETSC_COMM_SELF, PETSC_ERR_PLIB, "PCASMWeightedGetScaling() reported weights before any were supplied");

    PetscCall(PCASMGetLocalSubmatrices(pc, &nsub, &submat));
    PetscCall(PetscMalloc1(nsub, &scaling));
    for (i = 0; i < nsub; i++) PetscCall(MatCreateVecs(submat[i], &scaling[i], NULL));

    /*
       A vanishing partition of unity must annihilate the correction. This is applied with
       PCApply() rather than KSPSolve() because a zero preconditioner makes no progress.
    */
    flg = PETSC_FALSE;
    PetscCall(PetscOptionsGetBool(NULL, NULL, "-check_zero_weights", &flg, NULL));
    if (flg == PETSC_TRUE) {
      for (i = 0; i < nsub; i++) PetscCall(VecSet(scaling[i], 0.0));
      PetscCall(PCASMWeightedSetScaling(pc, nsub, scaling));
      PetscCall(PCApply(pc, b, x));
      PetscCall(VecNorm(x, NORM_INFINITY, &e));
      PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Zero weights annihilate the correction: %s\n", PetscBools[e == 0.0]));
    }

    /* installing a second time also exercises replacing the weights on an already set up PC */
    for (i = 0; i < nsub; i++) PetscCall(VecSet(scaling[i], 1.0));
    PetscCall(PCASMWeightedSetScaling(pc, nsub, scaling));
    PetscCall(PCASMWeightedGetScaling(pc, &nstored, &stored));
    PetscCheck(nstored == nsub && stored != NULL, PETSC_COMM_SELF, PETSC_ERR_PLIB, "PCASMWeightedGetScaling() did not return the supplied weights");
    for (i = 0; i < nsub; i++) PetscCall(VecDestroy(&scaling[i]));
    PetscCall(PetscFree(scaling));
  }

  /* -------------------------------------------------------------------
                      Solve the linear system
     ------------------------------------------------------------------- */

  PetscCall(KSPSolve(ksp, b, x));

  /* -------------------------------------------------------------------
                      Compare result to the exact solution
     ------------------------------------------------------------------- */
  PetscCall(VecAXPY(x, -1.0, u));
  PetscCall(VecNorm(x, NORM_INFINITY, &e));

  flg = PETSC_FALSE;
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-print_error", &flg, NULL));
  if (flg == PETSC_TRUE) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Infinity norm of the error: %g\n", (double)e));

  /*
     Free work space.  All PETSc objects should be destroyed when they
     are no longer needed.
  */

  if (user_subdomains == PETSC_TRUE) {
    PetscScalar lhs, rhs;

    PetscCall(PCApply(pc, b, x));
    PetscCall(VecTDot(u, x, &lhs));
    PetscCall(PCApplyTranspose(pc, u, x));
    PetscCall(VecTDot(x, b, &rhs));
    PetscCheck(PetscAbsScalar(lhs - rhs) <= 100 * PETSC_MACHINE_EPSILON * PetscMax(1.0, PetscAbsScalar(lhs)), PETSC_COMM_WORLD, PETSC_ERR_PLIB, "Transpose mismatch %g", (double)PetscAbsScalar(lhs - rhs));
    for (i = 0; i < Nsub; i++) {
      PetscCall(ISDestroy(&is[i]));
      PetscCall(ISDestroy(&is_local[i]));
    }
    PetscCall(PetscFree(is));
    PetscCall(PetscFree(is_local));
  }
  PetscCall(KSPDestroy(&ksp));
  PetscCall(VecDestroy(&u));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(MatDestroy(&A));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

   test:
      suffix: 1
      args: -print_error

   test:
      suffix: transpose_local
      args: -user_set_subdomains
      output_file: output/empty.out

   test:
      suffix: weighted
      nsize: 2
      args: -ksp_converged_reason -mat_partitioning_type current -pc_asm_blocks 4 -pc_asm_type {{basic weighted}shared output}

   test:
      suffix: weighted_zero
      nsize: 2
      args: -pc_asm_blocks 4 -pc_asm_type weighted -check_zero_weights

TEST*/
