#include <petscdevice_cuda.h>
#include <../src/sys/objects/device/impls/cupm/cupmthrustutility.hpp>
#include <thrust/tuple.h>
#include <thrust/transform.h>
#include <thrust/device_ptr.h>
#include <thrust/iterator/counting_iterator.h>

#if PetscDefined(USE_COMPLEX)
struct complexscalelw {
  PetscReal rl, rw;
  PetscReal il, iw;

  __host__ __device__ PetscReal operator()(thrust::tuple<PetscReal, size_t> x) { return thrust::get<1>(x) % 2 ? thrust::get<0>(x) * iw + il : thrust::get<0>(x) * rw + rl; }
};
#endif

struct realscalelw {
  PetscReal l, w;

  realscalelw(PetscReal low, PetscReal width) : l(low), w(width) { }

  __host__ __device__ PetscReal operator()(PetscReal x) { return x * w + l; }
};

PETSC_INTERN PetscErrorCode PetscRandomCurandScale_Private(size_t n, PetscReal *val, PetscBool isneg, PetscReal rl, PetscReal rw, PetscReal il, PetscReal iw, cudaStream_t stream)
{
  thrust::device_ptr<PetscReal> pval = thrust::device_pointer_cast(val);

  PetscFunctionBegin;
  if (isneg == PETSC_TRUE) { /* complex case, need to scale differently */
#if PetscDefined(USE_COMPLEX)
    auto zibit = thrust::make_zip_iterator(thrust::make_tuple(pval, thrust::counting_iterator<size_t>(0)));

    PetscCallThrust(THRUST_CALL(thrust::transform, stream, zibit, zibit + n, pval, complexscalelw{rl, rw, il, iw}));
#else
    (void)il;
    (void)iw;
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_PLIB, "Negative array size %" PetscInt_FMT, (PetscInt)n);
#endif
  } else PetscCallThrust(THRUST_CALL(thrust::transform, stream, pval, pval + n, pval, realscalelw(rl, rw)));
  PetscFunctionReturn(PETSC_SUCCESS);
}
