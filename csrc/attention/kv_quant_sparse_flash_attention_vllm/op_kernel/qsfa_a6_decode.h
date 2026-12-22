/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the root of the software repository for the full license text.
 */

#pragma once

#include <cstdint>

#if defined(__CCE_AICORE__)
#define QSFA_POLICY_INLINE __aicore__ inline
#else
#define QSFA_POLICY_INLINE inline
#endif

namespace qsfa_a6 {
constexpr uint32_t HEADS = 64;
constexpr uint32_t VALUE_DIM = 512;
constexpr uint32_t TILE = 128;
constexpr uint32_t PARTIAL_VALUES = HEADS * VALUE_DIM;
constexpr uint32_t SLOT_FLOATS = PARTIAL_VALUES + 2 * HEADS;

// Host and device use the physical T, which does not change on graph replay.
QSFA_POLICY_INLINE uint32_t LaunchParts(uint32_t rows, uint32_t cores, uint32_t heads, uint32_t width)
{
    if (rows == 0 || heads != HEADS || width < 2048 || width > 2051) {
        return 1;
    }
    return rows <= cores / 4 ? 4 : (rows <= cores / 2 ? 2 : 1);
}

struct RowRange {
    uint32_t first;
    uint32_t count;
};

QSFA_POLICY_INLINE RowRange AssignRows(uint32_t rows, uint32_t cores, uint32_t core)
{
    const uint32_t extra = rows % cores;
    const uint32_t count = rows / cores;
    return {core * count + (core < extra ? core : extra), count + (core < extra)};
}

// The first cumulative length above row also skips empty batches.
template <typename Ends>
QSFA_POLICY_INLINE uint32_t FindBatch(Ends ends, uint32_t batches, uint32_t row)
{
    uint32_t first = 0;
    while (first < batches) {
        const uint32_t mid = first + (batches - first) / 2;
        if (static_cast<uint32_t>(ends[mid]) <= row) {
            first = mid + 1;
        } else {
            batches = mid;
        }
    }
    return first;
}

template <typename Indices>
QSFA_POLICY_INLINE uint32_t ValidPrefix(Indices &indices, uint64_t offset, uint32_t limit)
{
    if (limit == 0 || indices.GetValue(offset + limit - 1) >= 0) {
        return limit;
    }
    uint32_t first = 0;
    while (first < limit) {
        const uint32_t mid = first + (limit - first) / 2;
        if (indices.GetValue(offset + mid) >= 0) {
            first = mid + 1;
        } else {
            limit = mid;
        }
    }
    return first;
}

struct TileRange {
    uint32_t parts;
    uint32_t first;
    uint32_t end;
};

// Each participating part gets at least four full tiles' worth of work except for the final tail.
QSFA_POLICY_INLINE TileRange SplitRow(uint32_t valid, uint32_t capacity, uint32_t part)
{
    const uint32_t tiles = (valid + TILE - 1) / TILE;
    const uint32_t parts = capacity == 4 && tiles >= 16 ? 4 : (capacity >= 2 && tiles >= 8 ? 2 : 1);
    if (part >= parts) {
        return {parts, tiles, tiles};
    }
    return {parts, tiles * part / parts, tiles * (part + 1) / parts};
}

QSFA_POLICY_INLINE uint64_t PeerOffset(uint32_t row, uint32_t parts)
{
    return static_cast<uint64_t>(row) * (parts - 1) * SLOT_FLOATS;
}
} // namespace qsfa_a6

#undef QSFA_POLICY_INLINE
