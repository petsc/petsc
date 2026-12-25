#include <../src/ksp/ksp/impls/gmres/gmresimpl.h>
#include <petscblaslapack.h>

PetscErrorCode KSPComputeExtremeSingularValues_GMRES(KSP ksp, PetscReal *emax, PetscReal *emin)
{
  KSP_GMRES   *gmres = (KSP_GMRES *)ksp->data;
  PetscInt     n = gmres->it + 1, N = gmres->restart_size + 2;
  PetscBLASInt bn, bN, lwork, idummy;
  PetscScalar *R = gmres->Rsvd, *work = R + N * N, sdummy = 0;
  PetscReal   *realpart = gmres->Dsvd;

  PetscFunctionBegin;
  PetscCall(PetscBLASIntCast(n, &bn));
  PetscCall(PetscBLASIntCast(N, &bN));
  PetscCall(PetscBLASIntCast(5 * N, &lwork));
  PetscCall(PetscBLASIntCast(N, &idummy));
  if (n <= 0) {
    *emax = *emin = 1.0;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  /* copy R matrix to work space */
  PetscCall(PetscArraycpy(R, gmres->hh_origin, (gmres->restart_size + 2) * (gmres->restart_size + 1)));

  /* zero below diagonal garbage */
  for (PetscInt i = 0; i < n; i++) R[i * N + i + 1] = 0.0;

  /* compute Singular Values */
  PetscCall(PetscFPTrapPush(PETSC_FP_TRAP_OFF));
#if !PetscDefined(USE_COMPLEX)
  PetscCallLAPACKInfo("LAPACKgesvd", LAPACKgesvd_("N", "N", &bn, &bn, R, &bN, realpart, &sdummy, &idummy, &sdummy, &idummy, work, &lwork, &info));
#else
  PetscCallLAPACKInfo("LAPACKgesvd", LAPACKgesvd_("N", "N", &bn, &bn, R, &bN, realpart, &sdummy, &idummy, &sdummy, &idummy, work, &lwork, realpart + N, &info));
#endif
  PetscCall(PetscFPTrapPop());

  *emin = realpart[n - 1];
  *emax = realpart[0];
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode KSPComputeEigenvalues_GMRES(KSP ksp, PetscInt nmax, PetscReal *r, PetscReal *c, PetscInt *neig)
{
#if !PetscDefined(USE_COMPLEX)
  KSP_GMRES   *gmres = (KSP_GMRES *)ksp->data;
  PetscInt     n = gmres->it + 1, N = gmres->restart_size + 1, *perm;
  PetscBLASInt bn, bN, lwork, idummy;
  PetscScalar *R = gmres->Rsvd, *work = R + N * N, *realpart = gmres->Dsvd, *imagpart = realpart + N;
  PetscScalar  sdummy = 0;

  PetscFunctionBegin;
  PetscCall(PetscBLASIntCast(n, &bn));
  PetscCall(PetscBLASIntCast(N, &bN));
  PetscCall(PetscBLASIntCast(5 * N, &lwork));
  PetscCall(PetscBLASIntCast(N, &idummy));
  PetscCheck(nmax >= n, PetscObjectComm((PetscObject)ksp), PETSC_ERR_ARG_SIZ, "Not enough room in work space r and c for eigenvalues");
  *neig = n;

  if (!n) PetscFunctionReturn(PETSC_SUCCESS);

  /* copy R matrix to work space */
  PetscCall(PetscArraycpy(R, gmres->hes_origin, N * N));

  /* compute eigenvalues */
  PetscCall(PetscFPTrapPush(PETSC_FP_TRAP_OFF));
  PetscCallLAPACKInfo("LAPACKgeev", LAPACKgeev_("N", "N", &bn, R, &bN, realpart, imagpart, &sdummy, &idummy, &sdummy, &idummy, work, &lwork, &info));
  PetscCall(PetscFPTrapPop());
  PetscCall(PetscMalloc1(n, &perm));
  for (PetscInt i = 0; i < n; i++) perm[i] = i;
  PetscCall(PetscSortRealWithPermutation(n, realpart, perm));
  for (PetscInt i = 0; i < n; i++) {
    r[i] = realpart[perm[i]];
    c[i] = imagpart[perm[i]];
  }
  PetscCall(PetscFree(perm));
#else
  KSP_GMRES   *gmres = (KSP_GMRES *)ksp->data;
  PetscInt     n = gmres->it + 1, N = gmres->restart_size + 1, *perm;
  PetscScalar *R = gmres->Rsvd, *work = R + N * N, *eigs = work + 5 * N, sdummy;
  PetscBLASInt bn, bN, lwork, idummy;

  PetscFunctionBegin;
  PetscCall(PetscBLASIntCast(n, &bn));
  PetscCall(PetscBLASIntCast(N, &bN));
  PetscCall(PetscBLASIntCast(5 * N, &lwork));
  PetscCall(PetscBLASIntCast(N, &idummy));
  PetscCheck(nmax >= n, PetscObjectComm((PetscObject)ksp), PETSC_ERR_ARG_SIZ, "Not enough room in work space r and c for eigenvalues");
  *neig = n;

  if (!n) PetscFunctionReturn(PETSC_SUCCESS);

  /* copy R matrix to work space */
  PetscCall(PetscArraycpy(R, gmres->hes_origin, N * N));

  /* compute eigenvalues */
  PetscCall(PetscFPTrapPush(PETSC_FP_TRAP_OFF));
  PetscCallLAPACKInfo("LAPACKgeev", LAPACKgeev_("N", "N", &bn, R, &bN, eigs, &sdummy, &idummy, &sdummy, &idummy, work, &lwork, gmres->Dsvd, &info));
  PetscCall(PetscFPTrapPop());
  PetscCall(PetscMalloc1(n, &perm));
  for (PetscInt i = 0; i < n; i++) perm[i] = i;
  for (PetscInt i = 0; i < n; i++) r[i] = PetscRealPart(eigs[i]);
  PetscCall(PetscSortRealWithPermutation(n, r, perm));
  for (PetscInt i = 0; i < n; i++) {
    r[i] = PetscRealPart(eigs[perm[i]]);
    c[i] = PetscImaginaryPart(eigs[perm[i]]);
  }
  PetscCall(PetscFree(perm));
#endif
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode KSPComputeRitz_GMRES(KSP ksp, PetscBool ritz, PetscBool small, PetscInt *nrit, Vec S[], PetscReal *tetar, PetscReal *tetai)
{
  KSP_GMRES   *gmres = (KSP_GMRES *)ksp->data;
  PetscInt     NbrRitz, nb = 0, n;
  PetscInt    *perm;
  PetscScalar *H, *Q, *Ht; /* H Hessenberg matrix; Q matrix of eigenvectors of H */
  PetscScalar *wr, *wi;    /* Real and imaginary part of the Ritz values */
  PetscScalar *SR, *work, *t;
  PetscReal   *modul;
  PetscBLASInt bn, bN, lwork, idummy;
  PetscScalar  sdummy = 0;
  Mat          A;

  PetscFunctionBegin;
  /* Express sizes in PetscBLASInt for LAPACK routines*/
  PetscCall(PetscBLASIntCast(gmres->fullcycle ? gmres->restart_size : gmres->it + 1, &bn)); /* size of the Hessenberg matrix */
  PetscCall(PetscBLASIntCast(gmres->restart_size + 1, &bN));                                /* LDA of the Hessenberg matrix */
  PetscCall(PetscBLASIntCast(gmres->restart_size + 1, &idummy));
  PetscCall(PetscBLASIntCast(5 * (gmres->restart_size + 1) * (gmres->restart_size + 1), &lwork));

  /* NbrRitz: number of (Harmonic) Ritz pairs to extract */
  NbrRitz = PetscMin(*nrit, bn);
  PetscCall(KSPGetOperators(ksp, &A, NULL));
  PetscCall(MatGetSize(A, &n, NULL));
  NbrRitz = PetscMin(NbrRitz, n);

  PetscCall(PetscMalloc4(bN * bN, &H, bn * bn, &Q, bn, &wr, bn, &wi));

  /* copy H matrix to work space */
  PetscCall(PetscArraycpy(H, gmres->fullcycle ? gmres->hes_ritz : gmres->hes_origin, bN * bN));

  /* Modify H to compute Harmonic Ritz pairs H = H + H^{-T}*h^2_{m+1,m}e_m*e_m^T */
  if (ritz == PETSC_FALSE) {
    /* Transpose the Hessenberg matrix => Ht */
    PetscCall(PetscMalloc1(bn * bn, &Ht));
    for (PetscInt i = 0; i < bn; i++) {
      for (PetscInt j = 0; j < bn; j++) Ht[i * bn + j] = PetscConj(H[j * bN + i]);
    }
    /* Solve the system H^T*t = h^2_{m+1,m}e_m */
    PetscCall(PetscCalloc1(bn, &t));
    /* t = h^2_{m+1,m}e_m */
    if (gmres->fullcycle) t[bn - 1] = PetscSqr(gmres->hes_ritz[(bn - 1) * bN + bn]);
    else t[bn - 1] = PetscSqr(gmres->hes_origin[(bn - 1) * bN + bn]);

    /* Call the LAPACK routine dgesv to compute t = H^{-T}*t */
    {
      PetscBLASInt  nrhs = 1;
      PetscBLASInt *ipiv;
      PetscCall(PetscMalloc1(bn, &ipiv));
      PetscCallLAPACKInfo("LAPACKgesv", LAPACKgesv_(&bn, &nrhs, Ht, &bn, ipiv, t, &bn, &info));
      PetscCall(PetscFree(ipiv));
      PetscCall(PetscFree(Ht));
    }
    /* Form H + H^{-T}*h^2_{m+1,m}e_m*e_m^T */
    for (PetscInt i = 0; i < bn; i++) H[(bn - 1) * bn + i] += t[i];
    PetscCall(PetscFree(t));
  }

  /*
    Compute (Harmonic) Ritz pairs;
    For a real Ritz eigenvector at wr(j)  Q(:,j) columns contain the real right eigenvector
    For a complex Ritz pair of eigenvectors at wr(j), wi(j), wr(j+1), and wi(j+1), Q(:,j) + i Q(:,j+1) and Q(:,j) - i Q(:,j+1) are the two eigenvectors
  */
  {
#if PetscDefined(USE_COMPLEX)
    PetscReal *rwork = NULL;
#endif
    PetscCall(PetscMalloc1(lwork, &work));
    PetscCall(PetscFPTrapPush(PETSC_FP_TRAP_OFF));
#if !PetscDefined(USE_COMPLEX)
    PetscCallLAPACKInfo("LAPACKgeev", LAPACKgeev_("N", "V", &bn, H, &bN, wr, wi, &sdummy, &idummy, Q, &bn, work, &lwork, &info));
#else
    PetscCall(PetscMalloc1(2 * n, &rwork));
    PetscCallLAPACKInfo("LAPACKgeev", LAPACKgeev_("N", "V", &bn, H, &bN, wr, &sdummy, &idummy, Q, &bn, work, &lwork, rwork, &info));
    PetscCall(PetscFree(rwork));
#endif
    PetscCall(PetscFPTrapPop());
    PetscCall(PetscFree(work));
  }
  /* sort the (Harmonic) Ritz values */
  PetscCall(PetscMalloc2(bn, &modul, bn, &perm));
#if PetscDefined(USE_COMPLEX)
  for (PetscInt i = 0; i < bn; i++) modul[i] = PetscAbsScalar(wr[i]);
#else
  for (PetscInt i = 0; i < bn; i++) modul[i] = PetscSqrtReal(wr[i] * wr[i] + wi[i] * wi[i]);
#endif
  for (PetscInt i = 0; i < bn; i++) perm[i] = i;
  PetscCall(PetscSortRealWithPermutation(bn, modul, perm));

#if PetscDefined(USE_COMPLEX)
  /* sort extracted (Harmonic) Ritz pairs */
  nb = NbrRitz;
  PetscCall(PetscMalloc1(nb * bn, &SR));
  for (PetscInt i = 0; i < nb; i++) {
    if (small == PETSC_TRUE) {
      tetar[i] = PetscRealPart(wr[perm[i]]);
      tetai[i] = PetscImaginaryPart(wr[perm[i]]);
      PetscCall(PetscArraycpy(&SR[i * bn], &(Q[perm[i] * bn]), bn));
    } else {
      tetar[i] = PetscRealPart(wr[perm[bn - nb + i]]);
      tetai[i] = PetscImaginaryPart(wr[perm[bn - nb + i]]);
      PetscCall(PetscArraycpy(&SR[i * bn], &(Q[perm[bn - nb + i] * bn]), bn)); /* permute columns of Q */
    }
  }
#else
  /* count the number of extracted (Harmonic) Ritz pairs (with complex conjugates) */
  if (small == PETSC_TRUE) {
    while (nb < NbrRitz) {
      if (!wi[perm[nb]]) nb += 1;
      else {
        if (nb < NbrRitz - 1) nb += 2;
        else break;
      }
    }
    PetscCall(PetscMalloc1(nb * bn, &SR));
    for (PetscInt i = 0; i < nb; i++) {
      tetar[i] = wr[perm[i]];
      tetai[i] = wi[perm[i]];
      PetscCall(PetscArraycpy(&SR[i * bn], &(Q[perm[i] * bn]), bn));
    }
  } else {
    while (nb < NbrRitz) {
      if (wi[perm[bn - nb - 1]] == 0) nb += 1;
      else {
        if (nb < NbrRitz - 1) nb += 2;
        else break;
      }
    }
    PetscCall(PetscMalloc1(nb * bn, &SR)); /* bn rows, nb columns */
    for (PetscInt i = 0; i < nb; i++) {
      tetar[i] = wr[perm[bn - nb + i]];
      tetai[i] = wi[perm[bn - nb + i]];
      PetscCall(PetscArraycpy(&SR[i * bn], &(Q[perm[bn - nb + i] * bn]), bn)); /* permute columns of Q */
    }
  }
#endif
  PetscCall(PetscFree2(modul, perm));
  PetscCall(PetscFree4(H, Q, wr, wi));

  /* Form the (Harmonic) Ritz vectors S = SR*V, columns of VV correspond to the basis of the Krylov subspace */
  for (PetscInt j = 0; j < nb; j++) PetscCall(VecMAXPBY(S[j], bn, &SR[j * bn], 0, gmres->fullcycle ? gmres->vecb : &VEC_VV(0)));

  PetscCall(PetscFree(SR));
  *nrit = nb;
  PetscFunctionReturn(PETSC_SUCCESS);
}
