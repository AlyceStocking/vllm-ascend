/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "../qsfa_a6_decode.h"

namespace qsfa_a6 {
template <uint32_t Parts>
__simd_vf__ inline void ComputeBalancedMergeWeights(__ubuf__ float* stats)
{
    constexpr uint32_t heads = HEADS;
    MicroAPI::RegTensor<float> maxima[Parts];
    MicroAPI::RegTensor<float> sums[Parts];
    MicroAPI::RegTensor<float> globalMax;
    MicroAPI::RegTensor<float> denominator;
    MicroAPI::MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
#pragma unroll
    for (uint32_t part = 0; part < Parts; ++part) {
        MicroAPI::LoadAlign(maxima[part], stats + (2 * part) * heads);
        MicroAPI::LoadAlign(sums[part], stats + (2 * part + 1) * heads);
    }
    MicroAPI::Max(globalMax, maxima[0], maxima[1], all);
#pragma unroll
    for (uint32_t part = 2; part < Parts; ++part) {
        MicroAPI::Max(globalMax, globalMax, maxima[part], all);
    }
#pragma unroll
    for (uint32_t part = 0; part < Parts; ++part) {
        MicroAPI::Sub(maxima[part], maxima[part], globalMax, all);
        MicroAPI::Exp(maxima[part], maxima[part], all);
        MicroAPI::Mul(sums[part], sums[part], maxima[part], all);
    }
    MicroAPI::Add(denominator, sums[0], sums[1], all);
#pragma unroll
    for (uint32_t part = 2; part < Parts; ++part) {
        MicroAPI::Add(denominator, denominator, sums[part], all);
    }
#pragma unroll
    for (uint32_t part = 0; part < Parts; ++part) {
        MicroAPI::Div(sums[part], sums[part], denominator, all);
        MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(stats + part * heads, sums[part], all);
    }
    MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(stats + Parts * heads, globalMax, all);
    MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(stats + (Parts + 1) * heads, denominator, all);
}

// Each input O is already normalized within its part. Weight the owner on the
// first pass and keep subsequent accumulation in FP32 until the output cast.
template <bool FirstPeer>
__simd_vf__ inline void MergePeer(__ubuf__ float *out, __ubuf__ float *peer,
                                 __ubuf__ float *ownerWeights, __ubuf__ float *peerWeights)
{
    constexpr uint16_t lanes = 64;
    MicroAPI::RegTensor<float> localValue, peerValue, localWeight, peerWeight;
    auto all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
    for (uint16_t row = 0; row < HEADS; ++row) {
        if constexpr (FirstPeer) {
            MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(localWeight, ownerWeights + row);
        }
        MicroAPI::LoadAlign<float, MicroAPI::LoadDist::DIST_BRC_B32>(peerWeight, peerWeights + row);
        for (uint16_t col = 0; col < VALUE_DIM; col += lanes) {
            const uint32_t offset = row * VALUE_DIM + col;
            MicroAPI::LoadAlign(localValue, out + offset);
            MicroAPI::LoadAlign(peerValue, peer + offset);
            if constexpr (FirstPeer) {
                MicroAPI::Mul(localValue, localValue, localWeight, all);
            }
            MicroAPI::Mul(peerValue, peerValue, peerWeight, all);
            MicroAPI::Add(localValue, localValue, peerValue, all);
            MicroAPI::StoreAlign<float, MicroAPI::StoreDist::DIST_NORM_B32>(out + offset, localValue, all);
        }
    }
}
} // namespace qsfa_a6
