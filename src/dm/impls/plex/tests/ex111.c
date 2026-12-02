static char help[] = "Compares the Jacobian assembly time of a vector Lagrange field with that of the same problem posed as scalar fields.\n\
The bilinear form int grad u : grad v + grad u^T : grad v is assembled once with one Nc = dim component Lagrange field\n\
and once with dim scalar Lagrange fields. Both matrices are equal up to a permutation of the unknowns. Because\n\
PetscFEUpdateElementMat_Internal() accumulates only the nonzero component of each vector Lagrange basis function,\n\
both assemblies should take about the same time. Use -verbose to print the times.\n\n";

#include <petscdmplex.h>
#include <petscds.h>
#include <petsctime.h>

static void g3_vector(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, PetscReal u_tShift, const PetscReal x[], PetscInt numConstants, const PetscScalar constants[], PetscScalar g3[])
{
  for (PetscInt fc = 0; fc < dim; ++fc)
    for (PetscInt gc = 0; gc < dim; ++gc)
      for (PetscInt df = 0; df < dim; ++df)
        for (PetscInt dg = 0; dg < dim; ++dg) g3[((fc * dim + gc) * dim + df) * dim + dg] = (fc == gc && df == dg ? 1.0 : 0.0) + (fc == dg && gc == df ? 1.0 : 0.0);
}

// The (F, G) block of g3_vector() for the scalar field formulation
#define DEFINE_G3_SCALAR(F, G) \
  static void g3_scalar_##F##G(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, PetscReal u_tShift, const PetscReal x[], PetscInt numConstants, const PetscScalar constants[], PetscScalar g3[]) \
  { \
    for (PetscInt df = 0; df < dim; ++df) \
      for (PetscInt dg = 0; dg < dim; ++dg) g3[df * dim + dg] = ((F) == (G) && df == dg ? 1.0 : 0.0) + ((F) == dg && (G) == df ? 1.0 : 0.0); \
  }
DEFINE_G3_SCALAR(0, 0)
DEFINE_G3_SCALAR(0, 1)
DEFINE_G3_SCALAR(0, 2)
DEFINE_G3_SCALAR(1, 0)
DEFINE_G3_SCALAR(1, 1)
DEFINE_G3_SCALAR(1, 2)
DEFINE_G3_SCALAR(2, 0)
DEFINE_G3_SCALAR(2, 1)
DEFINE_G3_SCALAR(2, 2)

static PetscPointJacFn *g3_scalar[3][3] = {
  {g3_scalar_00, g3_scalar_01, g3_scalar_02},
  {g3_scalar_10, g3_scalar_11, g3_scalar_12},
  {g3_scalar_20, g3_scalar_21, g3_scalar_22}
};

// Assemble the Jacobian on a copy of dm with either one vector field or dim scalar fields, and return its norm and the assembly time
static PetscErrorCode AssembleJacobian(DM dm, PetscInt k, PetscBool vector, PetscReal *norm, PetscLogDouble *time)
{
  DM             cdm;
  PetscDS        ds;
  Mat            J;
  Vec            locX;
  IS             cellIS;
  PetscFormKey   key;
  PetscLogDouble t0, t1;
  PetscInt       dim, cStart, cEnd;

  PetscFunctionBeginUser;
  PetscCall(DMClone(dm, &cdm));
  PetscCall(DMGetDimension(cdm, &dim));
  PetscCheck(dim <= 3, PETSC_COMM_WORLD, PETSC_ERR_SUP, "Dimension %" PetscInt_FMT " > 3", dim);
  for (PetscInt f = 0; f < (vector == PETSC_TRUE ? 1 : dim); ++f) {
    PetscFE fe;

    PetscCall(PetscFECreateLagrange(PETSC_COMM_WORLD, dim, vector == PETSC_TRUE ? dim : 1, PETSC_FALSE, k, PETSC_DETERMINE, &fe));
    PetscCall(DMSetField(cdm, f, NULL, (PetscObject)fe));
    PetscCall(PetscFEDestroy(&fe));
  }
  PetscCall(DMCreateDS(cdm));
  PetscCall(DMGetDS(cdm, &ds));
  if (vector == PETSC_TRUE) PetscCall(PetscDSSetJacobian(ds, 0, 0, NULL, NULL, NULL, g3_vector));
  else
    for (PetscInt f = 0; f < dim; ++f)
      for (PetscInt g = 0; g < dim; ++g) PetscCall(PetscDSSetJacobian(ds, f, g, NULL, NULL, NULL, g3_scalar[f][g]));
  PetscCall(DMCreateMatrix(cdm, &J));
  PetscCall(DMGetLocalVector(cdm, &locX));
  PetscCall(VecZeroEntries(locX));
  PetscCall(DMPlexGetHeightStratum(cdm, 0, &cStart, &cEnd));
  PetscCall(ISCreateStride(PETSC_COMM_SELF, cEnd - cStart, cStart, 1, &cellIS));
  key.label = NULL;
  key.value = 0;
  key.field = 0;
  key.part  = 0;
  PetscCall(PetscTime(&t0));
  PetscCall(DMPlexComputeJacobianByKey(cdm, key, cellIS, 0.0, 0.0, locX, NULL, J, J, NULL));
  PetscCall(PetscTime(&t1));
  *time = t1 - t0;
  PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, time, 1, MPIU_PETSCLOGDOUBLE, MPI_MAX, PETSC_COMM_WORLD));
  PetscCall(MatNorm(J, NORM_FROBENIUS, norm));
  PetscCall(ISDestroy(&cellIS));
  PetscCall(DMRestoreLocalVector(cdm, &locX));
  PetscCall(MatDestroy(&J));
  PetscCall(DMDestroy(&cdm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM             dm;
  PetscReal      normVector, normScalar, ratioMax = 5.0;
  PetscLogDouble timeVector, timeScalar;
  PetscInt       k = 2;
  PetscBool      simplex, verbose = PETSC_FALSE;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscOptionsBegin(PETSC_COMM_WORLD, "", "Vector element assembly options", "DMPLEX");
  PetscCall(PetscOptionsInt("-k", "Polynomial degree of the Lagrange element", "ex111.c", k, &k, NULL));
  PetscCall(PetscOptionsReal("-ratio_max", "Largest acceptable ratio of vector to scalar assembly time", "ex111.c", ratioMax, &ratioMax, NULL));
  PetscCall(PetscOptionsBool("-verbose", "Print and compare the assembly times", "ex111.c", verbose, &verbose, NULL));
  PetscOptionsEnd();
  PetscCall(DMCreate(PETSC_COMM_WORLD, &dm));
  PetscCall(DMSetType(dm, DMPLEX));
  PetscCall(DMSetFromOptions(dm));
  PetscCall(DMPlexIsSimplex(dm, &simplex));
  PetscCheck(simplex == PETSC_FALSE, PETSC_COMM_WORLD, PETSC_ERR_SUP, "This test uses a tensor product mesh");

  PetscCall(AssembleJacobian(dm, k, PETSC_TRUE, &normVector, &timeVector));
  PetscCall(AssembleJacobian(dm, k, PETSC_FALSE, &normScalar, &timeScalar));
  // Wall-clock times vary from run to run, so print the timing comparison only on request
  if (verbose == PETSC_TRUE) {
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Vector field %g s, scalar fields %g s, ratio %g\n", timeVector, timeScalar, timeVector / timeScalar));
    if (timeVector <= ratioMax * timeScalar) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Vector field assembly costs about the same as scalar field assembly\n"));
    else PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Vector field assembly (%g) is more than %g times slower than scalar field assembly (%g)\n", (double)timeVector, (double)ratioMax, (double)timeScalar));
  }
  if (PetscAbsReal(normVector - normScalar) < 1.0e-10 * normScalar) PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Vector and scalar formulations give the same Jacobian\n"));
  else PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Jacobian norms differ: vector %g, scalar %g\n", (double)normVector, (double)normScalar));
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  test:
    suffix: q2
    args: -dm_plex_dim 3 -dm_plex_simplex 0 -dm_plex_box_faces 2,2,2 -k 2

TEST*/
