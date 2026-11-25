#pragma once
#include <limits>
inline float test_mask(int token, int query, int n, int nq) {
    // Include masked holes and an entirely invisible split for a query.
    if (token > n - nq + query ||
        (token > 0 && ((token / 37 + query) % 7 == 1 || (query % 3 == 1 && token < 512))))
        return -std::numeric_limits<float>::infinity();
    return ((token + 3 * query) % 9 - 4) * 0.125f;
}
