#pragma once

#include <vector>
#include <sycl/sycl.hpp>

namespace Petsc
{

namespace device
{

namespace sypm // SYcl Programming Model
{

// GPU devices on the level_zero backend. Other backends, such as OpenCL, can list the same physical GPU.
std::vector<sycl::device> get_level_zero_gpus();

} // namespace sypm

} // namespace device

} // namespace Petsc
