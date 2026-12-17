#pragma once

// The forward header declares this type for dropout. This translation unit
// instantiates only the dropout-free inference specialization.
namespace at {
struct PhiloxCudaState {};
}
