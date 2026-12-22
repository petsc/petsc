static char help[] = "Matrix-free Laplacian on hexahedral meshes using tensor-product sum factorization.\n\
The pointwise physics is a user-replaceable function, in the spirit of PetscDS\n\
pointwise functions and libCEED QFunctions.\n\n";

/*
  This example applies the weak Laplacian y = A x cell by cell without assembling A.
  On each cell, sum factorization evaluates the reference gradient at the tensor-product
  quadrature points with 1D contractions, applies the pointwise physics, and integrates
  back against the reference gradient of the test functions. For degree p in 3D, this
  costs O(p^4) per cell instead of the O(p^6) of a dense element matrix.

  Algorithm: M. Kronbichler and K. Kormann, A generic interface for parallel cell-based
  finite element operator application, Computers and Fluids 63, 2012.
  Kernel interface: M. Knepley, J. Brown, K. Rupp and B. Smith, Achieving high performance
  with unified residual evaluation, arXiv:1309.1204, 2013.

  To change the PDE, replace LaplacianPointwise(). The sum factorization in Grad3D() and
  GradT3D() does not depend on the physics.

  DMPlexSetClosurePermutationTensor() makes DMPlexVecGetClosure() return cell values in
  lexicographic tensor order, which the 1D contractions require. The example assumes affine
  hexahedra, so that the cell Jacobian is constant.

  The option -verify compares the result with a dense, unfactorized evaluation that uses
  the same 1D basis, and with DMPlexComputeResidualByKey() on a second DM that does not
  have the tensor closure permutation.

  Example:
    ./ex21 -dm_plex_dim 3 -dm_plex_simplex 0 -dm_plex_box_faces 4,4,4 -petscspace_degree 4 -verify
*/

#include <petscdmplex.h>
#include <petscds.h>

typedef struct {
  PetscBool verify; // Compare with the dense and PETSc FEM evaluations
  PetscBool bench;  // Time repeated operator applications
  PetscInt  niter;  // Number of timed applications
} AppCtx;

// 1D tabulation of the Lagrange basis at the 1D quadrature points
typedef struct {
  PetscInt   nd; // number of 1D basis functions, degree + 1
  PetscInt   nq; // number of 1D quadrature points
  PetscReal *B;  // values, B[q * nd + i]
  PetscReal *D;  // derivatives, D[q * nd + i]
  PetscReal *Bt; // transpose of B, Bt[i * nq + q]
  PetscReal *Dt; // transpose of D, Dt[i * nq + q]
  PetscReal *w;  // quadrature weights
} Basis1D;

// Pointwise physics: maps the reference gradient at one quadrature point to the flux that multiplies the reference gradient of the test function
typedef void PointwiseFn(PetscInt dim, const PetscScalar grad[], const PetscReal invJ[], PetscReal detJ, PetscReal w, PetscScalar res[]);

static PetscErrorCode ProcessOptions(MPI_Comm comm, AppCtx *options)
{
  PetscFunctionBeginUser;
  options->verify = PETSC_FALSE;
  options->bench  = PETSC_FALSE;
  options->niter  = 100;
  PetscOptionsBegin(comm, "", "Sum factorization options", "DMPLEX");
  PetscCall(PetscOptionsBool("-verify", "Compare with dense and PETSc FEM evaluations", "ex21.c", options->verify, &options->verify, NULL));
  PetscCall(PetscOptionsBool("-bench", "Time repeated operator applications", "ex21.c", options->bench, &options->bench, NULL));
  PetscCall(PetscOptionsBoundedInt("-niter", "Number of timed applications", "ex21.c", options->niter, &options->niter, NULL, 1));
  PetscOptionsEnd();
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Value and derivative of the Lagrange polynomial i on nodes[] at x. If x is another node, the usual formula L_i(x) sum_j 1/(x - x_j) gives 0 * inf. In that case, compute the derivative directly.
static void LagrangeEval1D(const PetscReal nodes[], PetscInt nd, PetscReal x, PetscInt i, PetscReal *L, PetscReal *dL)
{
  PetscReal Li = 1.0, dsum = 0.0, num = 1.0, den = 1.0;
  PetscInt  k = -1;

  for (PetscInt j = 0; j < nd; ++j) {
    if (j == i) continue;
    if (PetscAbsReal(x - nodes[j]) < PETSC_SMALL) k = j;
    Li *= (x - nodes[j]) / (nodes[i] - nodes[j]);
  }
  if (k < 0) {
    for (PetscInt j = 0; j < nd; ++j)
      if (j != i) dsum += 1.0 / (x - nodes[j]);
    *L  = Li;
    *dL = Li * dsum;
    return;
  }
  for (PetscInt j = 0; j < nd; ++j) {
    if (j == i) continue;
    den *= nodes[i] - nodes[j];
    if (j != k) num *= nodes[k] - nodes[j];
  }
  *L  = 0.0;
  *dL = num / den;
}

// Tabulate the 1D basis on the Gauss-Lobatto-Legendre nodes, which are the default PETSc Lagrange nodes, at a Gauss-Legendre rule with the same number of points per direction as the PetscFE quadrature
static PetscErrorCode Basis1DCreate(PetscFE fe, Basis1D *b)
{
  PetscSpace      sp;
  PetscQuadrature quad;
  PetscInt        degree, nd, nq, Nq;
  PetscReal      *nodes, *nodeWeights, *points, *weights;

  PetscFunctionBeginUser;
  PetscCall(PetscFEGetBasisSpace(fe, &sp));
  PetscCall(PetscSpaceGetDegree(sp, &degree, NULL));
  PetscCall(PetscFEGetQuadrature(fe, &quad));
  PetscCall(PetscQuadratureGetData(quad, NULL, NULL, &Nq, NULL, NULL));
  nd = degree + 1;
  for (nq = 1; nq * nq * nq < Nq; ++nq);
  PetscCheck(nq * nq * nq == Nq, PETSC_COMM_SELF, PETSC_ERR_SUP, "Number of quadrature points %" PetscInt_FMT " is not a perfect cube", Nq);
  b->nd = nd;
  b->nq = nq;
  PetscCall(PetscMalloc5(nq * nd, &b->B, nq * nd, &b->D, nd * nq, &b->Bt, nd * nq, &b->Dt, nq, &b->w));
  PetscCall(PetscMalloc4(nd, &nodes, nd, &nodeWeights, nq, &points, nq, &weights));
  PetscCall(PetscDTGaussLobattoLegendreQuadrature(nd, PETSCGAUSSLOBATTOLEGENDRE_VIA_LINEAR_ALGEBRA, nodes, nodeWeights));
  PetscCall(PetscDTGaussQuadrature(nq, -1.0, 1.0, points, weights));
  for (PetscInt q = 0; q < nq; ++q) {
    for (PetscInt i = 0; i < nd; ++i) {
      PetscReal L, dL;

      LagrangeEval1D(nodes, nd, points[q], i, &L, &dL);
      b->B[q * nd + i]  = L;
      b->D[q * nd + i]  = dL;
      b->Bt[i * nq + q] = L;
      b->Dt[i * nq + q] = dL;
    }
    b->w[q] = weights[q];
  }
  PetscCall(PetscFree4(nodes, nodeWeights, points, weights));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode Basis1DDestroy(Basis1D *b)
{
  PetscFunctionBeginUser;
  PetscCall(PetscFree5(b->B, b->D, b->Bt, b->Dt, b->w));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Apply the 1D matrices Ax, Ay, Az along x, y, z to u[(iz * nd + iy) * nd + ix] and write g[(qz * nq + qy) * nq + qx]
static void Interpolate3D(const PetscReal Ax[], const PetscReal Ay[], const PetscReal Az[], PetscInt nq, PetscInt nd, const PetscScalar u[], PetscScalar g[], PetscScalar t1[], PetscScalar t2[])
{
  for (PetscInt iz = 0; iz < nd; ++iz)
    for (PetscInt iy = 0; iy < nd; ++iy)
      for (PetscInt qx = 0; qx < nq; ++qx) {
        PetscScalar s = 0.0;

        for (PetscInt ix = 0; ix < nd; ++ix) s += Ax[qx * nd + ix] * u[(iz * nd + iy) * nd + ix];
        t1[(iz * nd + iy) * nq + qx] = s;
      }
  for (PetscInt iz = 0; iz < nd; ++iz)
    for (PetscInt qy = 0; qy < nq; ++qy)
      for (PetscInt qx = 0; qx < nq; ++qx) {
        PetscScalar s = 0.0;

        for (PetscInt iy = 0; iy < nd; ++iy) s += Ay[qy * nd + iy] * t1[(iz * nd + iy) * nq + qx];
        t2[(iz * nq + qy) * nq + qx] = s;
      }
  for (PetscInt qz = 0; qz < nq; ++qz)
    for (PetscInt qy = 0; qy < nq; ++qy)
      for (PetscInt qx = 0; qx < nq; ++qx) {
        PetscScalar s = 0.0;

        for (PetscInt iz = 0; iz < nd; ++iz) s += Az[qz * nd + iz] * t2[(iz * nq + qy) * nq + qx];
        g[(qz * nq + qy) * nq + qx] = s;
      }
}

// Adjoint of Interpolate3D(): apply the transposed 1D matrices to g and add the result to v
static void Integrate3DAdd(const PetscReal Atx[], const PetscReal Aty[], const PetscReal Atz[], PetscInt nq, PetscInt nd, const PetscScalar g[], PetscScalar v[], PetscScalar t1[], PetscScalar t2[])
{
  for (PetscInt iz = 0; iz < nd; ++iz)
    for (PetscInt qy = 0; qy < nq; ++qy)
      for (PetscInt qx = 0; qx < nq; ++qx) {
        PetscScalar s = 0.0;

        for (PetscInt qz = 0; qz < nq; ++qz) s += Atz[iz * nq + qz] * g[(qz * nq + qy) * nq + qx];
        t2[(iz * nq + qy) * nq + qx] = s;
      }
  for (PetscInt iz = 0; iz < nd; ++iz)
    for (PetscInt iy = 0; iy < nd; ++iy)
      for (PetscInt qx = 0; qx < nq; ++qx) {
        PetscScalar s = 0.0;

        for (PetscInt qy = 0; qy < nq; ++qy) s += Aty[iy * nq + qy] * t2[(iz * nq + qy) * nq + qx];
        t1[(iz * nd + iy) * nq + qx] = s;
      }
  for (PetscInt iz = 0; iz < nd; ++iz)
    for (PetscInt iy = 0; iy < nd; ++iy)
      for (PetscInt ix = 0; ix < nd; ++ix) {
        PetscScalar s = 0.0;

        for (PetscInt qx = 0; qx < nq; ++qx) s += Atx[ix * nq + qx] * t1[(iz * nd + iy) * nq + qx];
        v[(iz * nd + iy) * nd + ix] += s;
      }
}

// Reference gradient of u at the quadrature points, one component per call to Interpolate3D()
static void Grad3D(const Basis1D *b, const PetscScalar u[], PetscScalar Gx[], PetscScalar Gy[], PetscScalar Gz[], PetscScalar t1[], PetscScalar t2[])
{
  Interpolate3D(b->D, b->B, b->B, b->nq, b->nd, u, Gx, t1, t2);
  Interpolate3D(b->B, b->D, b->B, b->nq, b->nd, u, Gy, t1, t2);
  Interpolate3D(b->B, b->B, b->D, b->nq, b->nd, u, Gz, t1, t2);
}

// Transpose of Grad3D(): v = sum_d (d phi / d xi_d)^T G_d
static void GradT3D(const Basis1D *b, const PetscScalar Gx[], const PetscScalar Gy[], const PetscScalar Gz[], PetscScalar v[], PetscScalar t1[], PetscScalar t2[])
{
  for (PetscInt i = 0; i < b->nd * b->nd * b->nd; ++i) v[i] = 0.0;
  Integrate3DAdd(b->Dt, b->Bt, b->Bt, b->nq, b->nd, Gx, v, t1, t2);
  Integrate3DAdd(b->Bt, b->Dt, b->Bt, b->nq, b->nd, Gy, v, t1, t2);
  Integrate3DAdd(b->Bt, b->Bt, b->Dt, b->nq, b->nd, Gz, v, t1, t2);
}

// Laplacian: res = w |detJ| invJ invJ^T grad, where grad is the reference gradient and the physical gradient is invJ^T grad
static void LaplacianPointwise(PetscInt dim, const PetscScalar grad[], const PetscReal invJ[], PetscReal detJ, PetscReal w, PetscScalar res[])
{
  for (PetscInt d = 0; d < dim; ++d) {
    PetscScalar val = 0.0;

    for (PetscInt k = 0; k < dim; ++k) {
      PetscReal G = 0.0;

      for (PetscInt e = 0; e < dim; ++e) G += invJ[d * dim + e] * invJ[k * dim + e];
      val += G * grad[k];
    }
    res[d] = w * PetscAbsReal(detJ) * val;
  }
}

// PetscDS pointwise functions for the same weak form. DMPlexComputeResidualByKey() uses them in -verify.
static void f0_zero(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f0[])
{
  f0[0] = 0.0;
}

static void f1_grad(PetscInt dim, PetscInt Nf, PetscInt NfAux, const PetscInt uOff[], const PetscInt uOff_x[], const PetscScalar u[], const PetscScalar u_t[], const PetscScalar u_x[], const PetscInt aOff[], const PetscInt aOff_x[], const PetscScalar a[], const PetscScalar a_t[], const PetscScalar a_x[], PetscReal t, const PetscReal x[], PetscInt numConstants, const PetscScalar constants[], PetscScalar f1[])
{
  for (PetscInt d = 0; d < dim; ++d) f1[d] = u_x[d];
}

// Create the mesh and the Q_p discretization of the Laplacian. With tensor = PETSC_TRUE, closures of the DM use lexicographic tensor order.
static PetscErrorCode CreateDiscretization(MPI_Comm comm, PetscBool tensor, DM *dm)
{
  PetscFE   fe;
  PetscDS   ds;
  PetscInt  dim;
  PetscBool simplex;

  PetscFunctionBeginUser;
  PetscCall(DMCreate(comm, dm));
  PetscCall(DMSetType(*dm, DMPLEX));
  PetscCall(DMSetFromOptions(*dm));
  PetscCall(DMGetDimension(*dm, &dim));
  PetscCheck(dim == 3, comm, PETSC_ERR_SUP, "This example requires dim = 3. Use -dm_plex_dim 3, not %" PetscInt_FMT, dim);
  PetscCall(DMPlexIsSimplex(*dm, &simplex));
  PetscCheck(simplex == PETSC_FALSE, comm, PETSC_ERR_SUP, "This example requires hexahedral cells. Use -dm_plex_simplex 0");
  PetscCall(PetscFECreateDefault(PETSC_COMM_SELF, dim, 1, PETSC_FALSE, NULL, PETSC_DETERMINE, &fe));
  PetscCall(DMSetField(*dm, 0, NULL, (PetscObject)fe));
  PetscCall(PetscFEDestroy(&fe));
  PetscCall(DMCreateDS(*dm));
  PetscCall(DMGetDS(*dm, &ds));
  PetscCall(PetscDSSetResidual(ds, 0, f0_zero, f1_grad));
  if (tensor == PETSC_TRUE) PetscCall(DMPlexSetClosurePermutationTensor(*dm, PETSC_DETERMINE, NULL));
  PetscCall(DMGetCoordinatesLocalSetUp(*dm));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// y = A x with sum factorization, cell by cell
static PetscErrorCode ApplySumFact(DM dm, Vec x, Vec y, const Basis1D *b, PointwiseFn *physics)
{
  PetscSection section;
  Vec          locX, locY;
  PetscScalar *t1, *t2, *Gx, *Gy, *Gz, *ye;
  PetscInt     nq = b->nq, nd3 = b->nd * b->nd * b->nd, nq3 = b->nq * b->nq * b->nq, n = PetscMax(b->nd, b->nq), cStart, cEnd;

  PetscFunctionBeginUser;
  PetscCall(PetscMalloc6(n * n * n, &t1, n * n * n, &t2, nq3, &Gx, nq3, &Gy, nq3, &Gz, nd3, &ye));
  PetscCall(DMGetLocalSection(dm, &section));
  PetscCall(DMGetLocalVector(dm, &locX));
  PetscCall(DMGetLocalVector(dm, &locY));
  PetscCall(DMGlobalToLocal(dm, x, INSERT_VALUES, locX));
  PetscCall(VecSet(locY, 0.0));
  PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
  for (PetscInt c = cStart; c < cEnd; ++c) {
    PetscScalar *ue = NULL;
    PetscReal    J[9], invJ[9], detJ;
    PetscInt     csize;

    PetscCall(DMPlexVecGetClosure(dm, section, locX, c, &csize, &ue));
    PetscCheck(csize == nd3, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Closure size %" PetscInt_FMT " != %" PetscInt_FMT, csize, nd3);
    PetscCall(DMPlexComputeCellGeometryFEM(dm, c, NULL, NULL, J, invJ, &detJ));
    Grad3D(b, ue, Gx, Gy, Gz, t1, t2);
    for (PetscInt q = 0; q < nq3; ++q) {
      PetscScalar grad[3] = {Gx[q], Gy[q], Gz[q]}, res[3];
      PetscReal   w       = b->w[q / (nq * nq)] * b->w[(q / nq) % nq] * b->w[q % nq];

      physics(3, grad, invJ, detJ, w, res);
      Gx[q] = res[0];
      Gy[q] = res[1];
      Gz[q] = res[2];
    }
    GradT3D(b, Gx, Gy, Gz, ye, t1, t2);
    PetscCall(DMPlexVecRestoreClosure(dm, section, locX, c, &csize, &ue));
    PetscCall(DMPlexVecSetClosure(dm, section, locY, c, ye, ADD_VALUES));
  }
  PetscCall(VecSet(y, 0.0));
  PetscCall(DMLocalToGlobal(dm, locY, ADD_VALUES, y));
  PetscCall(DMRestoreLocalVector(dm, &locX));
  PetscCall(DMRestoreLocalVector(dm, &locY));
  PetscCall(PetscFree6(t1, t2, Gx, Gy, Gz, ye));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// y = A x with the dense 3D tabulation of the same basis, without sum factorization
static PetscErrorCode ApplyDense(DM dm, Vec x, Vec y, const Basis1D *b, PointwiseFn *physics)
{
  PetscSection section;
  Vec          locX, locY;
  PetscReal   *D3;
  PetscScalar *ye;
  PetscInt     nd = b->nd, nq = b->nq, nd3 = nd * nd * nd, nq3 = nq * nq * nq, cStart, cEnd;

  PetscFunctionBeginUser;
  PetscCall(PetscMalloc2(nq3 * nd3 * 3, &D3, nd3, &ye));
  for (PetscInt q = 0; q < nq3; ++q) {
    PetscInt qz = q / (nq * nq), qy = (q / nq) % nq, qx = q % nq;

    for (PetscInt i = 0; i < nd3; ++i) {
      PetscInt iz = i / (nd * nd), iy = (i / nd) % nd, ix = i % nd;

      D3[(q * nd3 + i) * 3 + 0] = b->D[qx * nd + ix] * b->B[qy * nd + iy] * b->B[qz * nd + iz];
      D3[(q * nd3 + i) * 3 + 1] = b->B[qx * nd + ix] * b->D[qy * nd + iy] * b->B[qz * nd + iz];
      D3[(q * nd3 + i) * 3 + 2] = b->B[qx * nd + ix] * b->B[qy * nd + iy] * b->D[qz * nd + iz];
    }
  }
  PetscCall(DMGetLocalSection(dm, &section));
  PetscCall(DMGetLocalVector(dm, &locX));
  PetscCall(DMGetLocalVector(dm, &locY));
  PetscCall(DMGlobalToLocal(dm, x, INSERT_VALUES, locX));
  PetscCall(VecSet(locY, 0.0));
  PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
  for (PetscInt c = cStart; c < cEnd; ++c) {
    PetscScalar *ue = NULL;
    PetscReal    J[9], invJ[9], detJ;
    PetscInt     csize;

    PetscCall(DMPlexVecGetClosure(dm, section, locX, c, &csize, &ue));
    PetscCheck(csize == nd3, PETSC_COMM_SELF, PETSC_ERR_PLIB, "Closure size %" PetscInt_FMT " != %" PetscInt_FMT, csize, nd3);
    PetscCall(DMPlexComputeCellGeometryFEM(dm, c, NULL, NULL, J, invJ, &detJ));
    for (PetscInt i = 0; i < nd3; ++i) ye[i] = 0.0;
    for (PetscInt q = 0; q < nq3; ++q) {
      PetscScalar grad[3] = {0.0, 0.0, 0.0}, res[3];
      PetscReal   w       = b->w[q / (nq * nq)] * b->w[(q / nq) % nq] * b->w[q % nq];

      for (PetscInt i = 0; i < nd3; ++i)
        for (PetscInt d = 0; d < 3; ++d) grad[d] += ue[i] * D3[(q * nd3 + i) * 3 + d];
      physics(3, grad, invJ, detJ, w, res);
      for (PetscInt i = 0; i < nd3; ++i)
        for (PetscInt d = 0; d < 3; ++d) ye[i] += res[d] * D3[(q * nd3 + i) * 3 + d];
    }
    PetscCall(DMPlexVecRestoreClosure(dm, section, locX, c, &csize, &ue));
    PetscCall(DMPlexVecSetClosure(dm, section, locY, c, ye, ADD_VALUES));
  }
  PetscCall(VecSet(y, 0.0));
  PetscCall(DMLocalToGlobal(dm, locY, ADD_VALUES, y));
  PetscCall(DMRestoreLocalVector(dm, &locX));
  PetscCall(DMRestoreLocalVector(dm, &locY));
  PetscCall(PetscFree2(D3, ye));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// y = A x with DMPlexComputeResidualByKey() over all cells. The DM must not have the tensor closure permutation.
static PetscErrorCode ApplyPetscFEM(DM dm, Vec x, Vec y)
{
  Vec          locX, locY;
  IS           cellIS;
  PetscFormKey key = {NULL, 0, 0, 0};
  PetscInt     cStart, cEnd;

  PetscFunctionBeginUser;
  PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
  PetscCall(ISCreateStride(PETSC_COMM_SELF, cEnd - cStart, cStart, 1, &cellIS));
  PetscCall(DMGetLocalVector(dm, &locX));
  PetscCall(DMGetLocalVector(dm, &locY));
  PetscCall(DMGlobalToLocal(dm, x, INSERT_VALUES, locX));
  PetscCall(VecSet(locY, 0.0));
  PetscCall(DMPlexComputeResidualByKey(dm, key, cellIS, PETSC_MIN_REAL, locX, NULL, 0.0, locY, NULL));
  PetscCall(VecSet(y, 0.0));
  PetscCall(DMLocalToGlobal(dm, locY, ADD_VALUES, y));
  PetscCall(DMRestoreLocalVector(dm, &locX));
  PetscCall(DMRestoreLocalVector(dm, &locY));
  PetscCall(ISDestroy(&cellIS));
  PetscFunctionReturn(PETSC_SUCCESS);
}

// Report whether ||y - yref|| / ||yref|| is below tol
static PetscErrorCode CompareVectors(Vec y, Vec yref, PetscReal tol, const char name[])
{
  Vec       diff;
  PetscReal nd, nr;

  PetscFunctionBeginUser;
  PetscCall(VecDuplicate(y, &diff));
  PetscCall(VecWAXPY(diff, -1.0, yref, y));
  PetscCall(VecNorm(diff, NORM_2, &nd));
  PetscCall(VecNorm(yref, NORM_2, &nr));
  PetscCall(PetscPrintf(PetscObjectComm((PetscObject)y), "Sum factorization matches %s: %s\n", name, nd <= tol * nr ? "yes" : "NO"));
  if (nd > tol * nr) PetscCall(PetscPrintf(PetscObjectComm((PetscObject)y), "  relative difference %g\n", (double)(nd / nr)));
  PetscCall(VecDestroy(&diff));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc, char **argv)
{
  DM            dm;
  PetscFE       fe;
  PetscRandom   rnd;
  Vec           x, y;
  AppCtx        user;
  Basis1D       basis;
  PetscLogEvent applyEvent;

  PetscFunctionBeginUser;
  PetscCall(PetscInitialize(&argc, &argv, NULL, help));
  PetscCall(ProcessOptions(PETSC_COMM_WORLD, &user));
  PetscCall(PetscLogEventRegister("SumFactApply", DM_CLASSID, &applyEvent));
  PetscCall(CreateDiscretization(PETSC_COMM_WORLD, PETSC_TRUE, &dm));
  PetscCall(DMViewFromOptions(dm, NULL, "-dm_view"));
  PetscCall(DMGetField(dm, 0, NULL, (PetscObject *)&fe));
  PetscCall(Basis1DCreate(fe, &basis));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Sum factorization: degree %" PetscInt_FMT ", %" PetscInt_FMT " 1D basis functions, %" PetscInt_FMT " 1D quadrature points\n", basis.nd - 1, basis.nd, basis.nq));

  PetscCall(DMCreateGlobalVector(dm, &x));
  PetscCall(VecDuplicate(x, &y));
  PetscCall(PetscRandomCreate(PETSC_COMM_WORLD, &rnd));
  PetscCall(PetscRandomSetFromOptions(rnd));
  PetscCall(VecSetRandom(x, rnd));
  PetscCall(PetscRandomDestroy(&rnd));

  PetscCall(PetscLogEventBegin(applyEvent, dm, 0, 0, 0));
  PetscCall(ApplySumFact(dm, x, y, &basis, LaplacianPointwise));
  PetscCall(PetscLogEventEnd(applyEvent, dm, 0, 0, 0));

  if (user.verify == PETSC_TRUE) {
    DM  dmRef;
    Vec yref;

    PetscCall(VecDuplicate(x, &yref));
    PetscCall(ApplyDense(dm, x, yref, &basis, LaplacianPointwise));
    PetscCall(CompareVectors(y, yref, PETSC_SMALL, "dense evaluation"));
    // The reference DM has the same topology and global numbering, but its closures use the default order that PetscFE tabulation expects
    PetscCall(CreateDiscretization(PETSC_COMM_WORLD, PETSC_FALSE, &dmRef));
    PetscCall(ApplyPetscFEM(dmRef, x, yref));
    PetscCall(CompareVectors(y, yref, PETSC_SMALL, "DMPlexComputeResidualByKey()"));
    PetscCall(VecDestroy(&yref));
    PetscCall(DMDestroy(&dmRef));
  }

  if (user.bench == PETSC_TRUE) {
    PetscLogDouble t0, t1;
    PetscInt       cStart, cEnd, nc;

    PetscCall(DMPlexGetHeightStratum(dm, 0, &cStart, &cEnd));
    nc = cEnd - cStart;
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &nc, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
    PetscCall(PetscTime(&t0));
    for (PetscInt it = 0; it < user.niter; ++it) {
      PetscCall(PetscLogEventBegin(applyEvent, dm, 0, 0, 0));
      PetscCall(ApplySumFact(dm, x, y, &basis, LaplacianPointwise));
      PetscCall(PetscLogEventEnd(applyEvent, dm, 0, 0, 0));
    }
    PetscCall(PetscTime(&t1));
    PetscCall(PetscPrintf(PETSC_COMM_WORLD, "Benchmark: %" PetscInt_FMT " cells, %" PetscInt_FMT " applications, %g s per application\n", nc, user.niter, (double)((t1 - t0) / user.niter)));
  }

  PetscCall(Basis1DDestroy(&basis));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&y));
  PetscCall(DMDestroy(&dm));
  PetscCall(PetscFinalize());
  return 0;
}

/*TEST

  testset:
    requires: !complex
    args: -dm_plex_dim 3 -dm_plex_simplex 0 -verify

    test:
      suffix: p1
      args: -dm_plex_box_faces 2,2,2 -petscspace_degree 1

    test:
      suffix: p2
      args: -dm_plex_box_faces 2,2,2 -petscspace_degree 2

    test:
      suffix: p4
      args: -dm_plex_box_faces 3,2,2 -petscspace_degree 4

    test:
      suffix: p3_box
      args: -dm_plex_box_faces 2,3,2 -dm_plex_box_lower -1,0,0.5 -dm_plex_box_upper 2,1,1 -petscspace_degree 3

    test:
      suffix: p3_shear
      args: -dm_plex_box_faces 2,2,2 -dm_coord_remap -dm_coord_map shear -petscspace_degree 3

    test:
      suffix: p2_par
      nsize: 2
      args: -dm_plex_box_faces 4,2,2 -petscspace_degree 2

  test:
    suffix: bench
    requires: !complex
    args: -dm_plex_dim 3 -dm_plex_simplex 0 -dm_plex_box_faces 2,2,2 -petscspace_degree 2 -bench -niter 2
    filter: sed -e "s/, [0-9.e+-]* s per application//"

TEST*/
