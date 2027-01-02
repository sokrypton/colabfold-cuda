// Storage tag passed from the query writer to exactly one attention call.
// The normal ABI stays boolean unless this experiment is compiled in.
#pragma once
#include <stdint.h>
#ifndef LF_Q16_ROW_HI
#define LF_Q16_ROW_HI 0
#endif
namespace bytes16 {
#if LF_Q16_ROW_HI
using QueryBytes = uint8_t;
inline constexpr QueryBytes ROW_HI = 2;  // high byte of an already rounded half
#else
using QueryBytes = bool;
#endif
}  // namespace bytes16
