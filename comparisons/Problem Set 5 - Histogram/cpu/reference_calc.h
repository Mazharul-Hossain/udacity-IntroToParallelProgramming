#ifndef REFERENCE_H__
#define REFERENCE_H__

#include <cstddef>

// Reference Histogram calculation

void reference_calculation(const unsigned int *const vals,
                           unsigned int *const histo,
                           const std::size_t numBins,
                           const std::size_t numElems);

#endif
