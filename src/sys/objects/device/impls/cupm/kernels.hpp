#pragma once

#include <petscdevice_cupm.h>

namespace Petsc
{

namespace device
{

namespace cupm
{

namespace kernels
{

namespace util
{

// wrap a fixed-size coefficient array so the kernel receives it by value
template <typename Array>
struct Coefficients {
  using value_type = typename std::remove_extent<Array>::type;

  Array values;

  PETSC_HOSTDEVICE_INLINE_DECL value_type       &operator[](std::size_t i) noexcept { return values[i]; }
  PETSC_HOSTDEVICE_INLINE_DECL const value_type &operator[](std::size_t i) const noexcept { return values[i]; }

  // host complex coefficients can have weaker alignment than the device type
  template <typename T>
  PetscErrorCode copy(const T *src, std::size_t n = size()) noexcept
  {
    static_assert(sizeof(T) == sizeof(values[0]), "Mismatched coefficient sizes");

    PetscFunctionBegin;
    PetscCall(PetscMemcpy(values, src, n * sizeof(T)));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static constexpr std::size_t size() noexcept { return std::extent<Array>::value; }
};

template <typename SizeType, typename T>
PETSC_DEVICE_INLINE_DECL static void grid_stride_1D(const SizeType size, T &&func) noexcept
{
  const auto threads = static_cast<SizeType>(blockDim.x);

  for (SizeType i = blockIdx.x * threads + threadIdx.x; i < size; i += threads * gridDim.x) func(i);
  return;
}

} // namespace util

// partial sums and final dot products must not overlap across thread blocks
template <typename T>
PETSC_KERNEL_DECL static void sum_dots(std::size_t count, int groups, const T *partial, T *dots)
{
  util::grid_stride_1D(count, [&](std::size_t i) {
    T sum = 0;

    for (int j = 0; j < groups; ++j) sum += partial[i * groups + j];
    dots[i] = sum;
  });
}

} // namespace kernels

namespace functors
{

template <typename T>
class plus_equals {
public:
  using value_type = T;

  PETSC_HOSTDEVICE_DECL constexpr explicit plus_equals(value_type v = value_type{}) noexcept : v_{std::move(v)} { }

  PETSC_NODISCARD PETSC_HOSTDEVICE_INLINE_DECL constexpr value_type operator()(const value_type &val) const noexcept { return val + v_; }

private:
  value_type v_;
};

template <typename T>
class times_equals {
public:
  using value_type = T;

  PETSC_HOSTDEVICE_DECL constexpr explicit times_equals(value_type v = value_type{}) noexcept : v_{std::move(v)} { }

  PETSC_NODISCARD PETSC_HOSTDEVICE_INLINE_DECL constexpr value_type operator()(const value_type &val) const noexcept { return val * v_; }

private:
  value_type v_;
};

template <typename T>
class axpy {
public:
  using value_type = T;

  PETSC_HOSTDEVICE_DECL constexpr explicit axpy(value_type v = value_type{}) noexcept : v_{std::move(v)} { }

  PETSC_NODISCARD PETSC_HOSTDEVICE_INLINE_DECL constexpr value_type operator()(const value_type &x, const value_type &y) const noexcept { return v_ * x + y; }

private:
  value_type v_;
};

namespace
{

template <typename T>
PETSC_HOSTDEVICE_INLINE_DECL constexpr plus_equals<T> make_plus_equals(const T &v) noexcept
{
  return plus_equals<T>{v};
}

template <typename T>
PETSC_HOSTDEVICE_INLINE_DECL constexpr times_equals<T> make_times_equals(const T &v) noexcept
{
  return times_equals<T>{v};
}

template <typename T>
PETSC_HOSTDEVICE_INLINE_DECL constexpr axpy<T> make_axpy(const T &v) noexcept
{
  return axpy<T>{v};
}

} // anonymous namespace

} // namespace functors

} // namespace cupm

} // namespace device

} // namespace Petsc
