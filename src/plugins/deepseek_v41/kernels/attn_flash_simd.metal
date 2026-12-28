// M3+ (Apple Gen 15+) simdgroup_matrix port of attn_flash.metal (`MLX_SERVE_DSV41_FLASH_ATTN` / `--dsv41-flash-attn`).
// Evaluates a wide prompt span's attention in a single online-softmax kernel over blocks of BK = 128 keys
// (sliding window rows followed by DSA compressed picks), keeping scores S and probabilities P inside
// threadgroup memory (18.0 KiB at HGN=2 under TP=2; 23.0 KiB at HGN=4) with double-buffered 128-bit `uint4`
// register prefetch in both QK^T and PV phases.
// Preserves the exact grouped-store anchor line in `dst_of` so `flash_plan.simdRegionTwin` derives cleanly.
constexpr int D = 512;
constexpr int BK = 128;
constexpr int DK = 32;
constexpr int KS = 8;
constexpr int VD = 256;
constexpr int NSG = 4 * HGN;
constexpr int NT = 32 * NSG;
constexpr int RING = 1 << 30;
constexpr int PKS_WORDS = (HGN * 16 * BK > BK * DK) ? (HGN * 16 * BK) : (BK * DK);

const int l = int(threadgroup_position_in_grid.y);
const int wp = meta[0], W = meta[1], Wk = meta[2], K = meta[3];
const int H = meta[4];
const int NK = W + K;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint tid = sg * 32u + lane;
const int hgl = int(sg) >> 2;
const int hg = int(threadgroup_position_in_grid.x) * HGN + hgl;
const int qq = int(sg) & 3;
const int r0 = int(lane >> 3);
const int c0 = int(lane & 7u);

threadgroup int sel[2][BK];
threadgroup float red_max[NSG][16];
threadgroup float red_sum[NSG][16];
alignas(16) threadgroup ushort p_ks_raw[PKS_WORDS];
alignas(16) threadgroup uint4 work_raw[512]; // 8 KiB: holds Ks[1] in Phase 1, 2x sg_box in Phase 2, and Vs[2][8*256] in Phase 3

threadgroup T* Ks0 = (threadgroup T*)p_ks_raw;
threadgroup T* Ks1 = (threadgroup T*)work_raw;
threadgroup half* p_base = ((threadgroup half*)p_ks_raw) + hgl * (16 * BK);
threadgroup half* Vs0 = (threadgroup half*)work_raw;
threadgroup half* Vs1 = ((threadgroup half*)work_raw) + (KS * VD);
threadgroup float* sg_box = ((threadgroup float*)work_raw) + sg * 128u;

auto krow = [&](int s) -> const device T* {
  return s >= RING ? kw + size_t(s - RING) * D : comp + size_t(metal::max(s, 0)) * D;
};

metal::simdgroup_matrix<float, 8, 8> o_acc[2][16];
#pragma clang loop unroll(full)
for (int h8 = 0; h8 < 2; ++h8) {
#pragma clang loop unroll(full)
  for (int d8 = 0; d8 < 16; ++d8) {
    o_acc[h8][d8] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
}

const float scale = scal[0];
const int hg_head0 = 16 * hg;
float m_run[2][2] = {
  {sink[hg_head0 + r0], sink[hg_head0 + 4 + r0]},
  {sink[hg_head0 + 8 + r0], sink[hg_head0 + 12 + r0]}
};
float l_run[2][2] = {{1.0f, 1.0f}, {1.0f, 1.0f}};

const int nb = (NK + BK - 1) / BK;
for (int b = 0; b < nb; ++b) {
  const int sb = b & 1;
  if (int(tid) < BK) {
    const int c = b * BK + int(tid);
    int s = -1;
    if (c < W) {
      const int r = wp + l - (W - 1) + c;
      if (r >= 0 && r < Wk) s = RING | r;
    } else if (c < NK) {
      const int r = picks[size_t(l) * K + (c - W)];
      if (r >= 0) s = r;
    }
    sel[sb][tid] = s;
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  // ---- Phase 1: Double-buffered S = Q K^T over [16 heads, 32 keys] per quarter qq, tiled by DK = 32 across D = 512
  metal::simdgroup_matrix<float, 8, 8> sc_acc[2][4];
#pragma clang loop unroll(full)
  for (int h8 = 0; h8 < 2; ++h8) {
#pragma clang loop unroll(full)
    for (int kt8 = 0; kt8 < 4; ++kt8) {
      sc_acc[h8][kt8] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  constexpr uint K_VEC_TOTAL = uint(BK * (DK / 8)); // 512 uint4s (1 per thread at HGN=4, 2 at HGN=2, 4 at HGN=1)
  constexpr uint K_ITERS = (K_VEC_TOTAL + uint(NT) - 1u) / uint(NT);
  uint4 k_reg[K_ITERS];
  auto fetch_k = [&](int ds_idx) {
#pragma clang loop unroll(full)
    for (uint it = 0; it < K_ITERS; ++it) {
      const uint idx = tid + it * uint(NT);
      uint4 v = uint4(0);
      if (idx < K_VEC_TOTAL) {
        const int k_idx = int(idx >> 2);
        const int u_idx = int(idx & 3u) * 8;
        const int s_idx = sel[sb][k_idx];
        if (s_idx >= 0) v = *(const device uint4*)(krow(s_idx) + ds_idx * DK + u_idx);
      }
      k_reg[it] = v;
    }
  };
  auto store_k = [&](threadgroup T* dst_ks) {
#pragma clang loop unroll(full)
    for (uint it = 0; it < K_ITERS; ++it) {
      const uint idx = tid + it * uint(NT);
      if (idx < K_VEC_TOTAL) {
        const int k_idx = int(idx >> 2);
        const int u_idx = int(idx & 3u) * 8;
        *(threadgroup uint4*)(dst_ks + k_idx * DK + u_idx) = k_reg[it];
      }
    }
  };

  const bool q_quarter_live = metal::simd_any(sel[sb][qq * 32 + int(lane)] >= 0);
  fetch_k(0);
  store_k(Ks0);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  for (int ds = 0; ds < D / DK; ++ds) {
    const bool more_ds = (ds + 1) < (D / DK);
    if (more_ds) fetch_k(ds + 1);

    if (q_quarter_live) {
      threadgroup T* cur_ks = ((ds & 1) == 0) ? Ks0 : Ks1;
      const bool use_qt = (QT != 0) && (ds >= (D - 64) / DK);
      const int q_stride = use_qt ? 64 : D;
      const device T* q_src = use_qt
          ? (qt + (size_t(l) * H + hg_head0) * 64 + (ds - (D - 64) / DK) * DK)
          : (q + (size_t(l) * H + hg_head0) * D + ds * DK);
#pragma clang loop unroll(full)
      for (int k8 = 0; k8 < DK / 8; ++k8) {
        metal::simdgroup_matrix<T, 8, 8> qf0, qf1;
        metal::simdgroup_load(qf0, q_src + 0 * size_t(q_stride) + k8 * 8, ulong(q_stride));
        metal::simdgroup_load(qf1, q_src + 8 * size_t(q_stride) + k8 * 8, ulong(q_stride));
#pragma clang loop unroll(full)
        for (int kt8 = 0; kt8 < 4; ++kt8) {
          metal::simdgroup_matrix<T, 8, 8> kf;
          metal::simdgroup_load(kf, cur_ks + (qq * 32 + kt8 * 8) * DK + k8 * 8, ulong(DK), ulong2(0, 0), true);
          metal::simdgroup_multiply_accumulate(sc_acc[0][kt8], qf0, kf, sc_acc[0][kt8]);
          metal::simdgroup_multiply_accumulate(sc_acc[1][kt8], qf1, kf, sc_acc[1][kt8]);
        }
      }
    }
    if (more_ds) {
      store_k(((ds & 1) == 0) ? Ks1 : Ks0);
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  // ---- Phase 2: Online softmax max/rescale/sum over the 128-key block, writing P (half) into p_base
  float s_val[2][2][4];
#pragma clang loop unroll(full)
  for (int h8 = 0; h8 < 2; ++h8) {
#pragma clang loop unroll(full)
    for (int kt8 = 0; kt8 < 4; kt8 += 2) {
      metal::simdgroup_store(sc_acc[h8][kt8], sg_box, ulong(8));
      metal::simdgroup_store(sc_acc[h8][kt8 + 1], sg_box + 64u, ulong(8));
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
      s_val[h8][0][kt8] = sg_box[lane];
      s_val[h8][1][kt8] = sg_box[lane + 32u];
      s_val[h8][0][kt8 + 1] = sg_box[64u + lane];
      s_val[h8][1][kt8 + 1] = sg_box[96u + lane];
      metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
  }

  bool ok_col[4];
#pragma clang loop unroll(full)
  for (int kt8 = 0; kt8 < 4; ++kt8) {
    ok_col[kt8] = sel[sb][qq * 32 + kt8 * 8 + c0] >= 0;
  }

#pragma clang loop unroll(full)
  for (int h8 = 0; h8 < 2; ++h8) {
#pragma clang loop unroll(full)
    for (int rhalf = 0; rhalf < 2; ++rhalf) {
      float m = -INFINITY;
#pragma clang loop unroll(full)
      for (int kt8 = 0; kt8 < 4; ++kt8) {
        if (ok_col[kt8]) m = metal::max(m, scale * s_val[h8][rhalf][kt8]);
      }
      m = metal::max(m, metal::simd_shuffle_xor(m, ushort(1)));
      m = metal::max(m, metal::simd_shuffle_xor(m, ushort(2)));
      m = metal::max(m, metal::simd_shuffle_xor(m, ushort(4)));
      if (c0 == 0) red_max[sg][h8 * 8 + rhalf * 4 + r0] = m;
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  const int s0 = hgl * 4;
  float mnew[2][2], alpha[2][2];
#pragma clang loop unroll(full)
  for (int h8 = 0; h8 < 2; ++h8) {
#pragma clang loop unroll(full)
    for (int rhalf = 0; rhalf < 2; ++rhalf) {
      const int lh = h8 * 8 + rhalf * 4 + r0;
      const float bm = metal::max(
          metal::max(red_max[s0][lh], red_max[s0 + 1][lh]),
          metal::max(red_max[s0 + 2][lh], red_max[s0 + 3][lh]));
      const float mn = metal::max(m_run[h8][rhalf], bm);
      const float al = metal::exp(m_run[h8][rhalf] - mn);
      mnew[h8][rhalf] = mn;
      alpha[h8][rhalf] = al;
      m_run[h8][rhalf] = mn;
    }
  }

#pragma clang loop unroll(full)
  for (int h8 = 0; h8 < 2; ++h8) {
#pragma clang loop unroll(full)
    for (int rhalf = 0; rhalf < 2; ++rhalf) {
      const int lh = h8 * 8 + rhalf * 4 + r0;
      float rs = 0.0f;
#pragma clang loop unroll(full)
      for (int kt8 = 0; kt8 < 4; ++kt8) {
        const float e = ok_col[kt8] ? metal::exp(scale * s_val[h8][rhalf][kt8] - mnew[h8][rhalf]) : 0.0f;
        p_base[lh * BK + qq * 32 + kt8 * 8 + c0] = half(e);
        rs += e;
      }
      rs += metal::simd_shuffle_xor(rs, ushort(1));
      rs += metal::simd_shuffle_xor(rs, ushort(2));
      rs += metal::simd_shuffle_xor(rs, ushort(4));
      if (c0 == 0) {
        red_sum[sg][lh] = rs;
      }
    }
  }

  // ---- Rescale O *= alpha per head row (skip whenever alpha == 1 across the simdgroup — IEEE-754 exact!)
  for (int h8 = 0; h8 < 2; ++h8) {
    const float a_lo = alpha[h8][0];
    const float a_hi = alpha[h8][1];
    const bool need_scale = (b > 0 || metal::isnan(a_lo) || metal::isnan(a_hi)) &&
                            metal::simd_any(!(a_lo == 1.0f && a_hi == 1.0f));
    if (need_scale) {
#pragma clang loop unroll(full)
      for (int d8 = 0; d8 < 16; d8 += 2) {
        metal::simdgroup_store(o_acc[h8][d8], sg_box, ulong(8));
        metal::simdgroup_store(o_acc[h8][d8 + 1], sg_box + 64u, ulong(8));
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        sg_box[lane] *= a_lo;
        sg_box[lane + 32u] *= a_hi;
        sg_box[64u + lane] *= a_lo;
        sg_box[96u + lane] *= a_hi;
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        metal::simdgroup_load(o_acc[h8][d8], sg_box, ulong(8));
        metal::simdgroup_load(o_acc[h8][d8 + 1], sg_box + 64u, ulong(8));
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
      }
    }
  }
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
  for (int h8 = 0; h8 < 2; ++h8) {
#pragma clang loop unroll(full)
    for (int rhalf = 0; rhalf < 2; ++rhalf) {
      const int lh = h8 * 8 + rhalf * 4 + r0;
      l_run[h8][rhalf] = l_run[h8][rhalf] * alpha[h8][rhalf] +
          (((red_sum[s0][lh] + red_sum[s0 + 1][lh]) + red_sum[s0 + 2][lh]) + red_sum[s0 + 3][lh]);
    }
  }

  // ---- Phase 3: Double-buffered O += P V with 128-bit `uint4` coalesced loads (32 sub-steps -> 16 barriers)
  constexpr uint V_VEC_TOTAL = uint(KS * (VD / 8)); // 256 uint4s
  constexpr uint V_ITERS = (V_VEC_TOTAL + uint(NT) - 1u) / uint(NT);
  uint4 v_reg[V_ITERS];
  auto fetch_v = [&](int step) {
    const int k_base = (step >> 1) * KS;
    const int d_half_off = (step & 1) * VD;
#pragma clang loop unroll(full)
    for (uint it = 0; it < V_ITERS; ++it) {
      const uint idx = tid + it * uint(NT);
      uint4 out_v = uint4(0);
      if (idx < V_VEC_TOTAL) {
        const int kr_i = int(idx >> 5);
        const int dc_i = int(idx & 31u) * 8;
        const int s_idx = sel[sb][k_base + kr_i];
        if (s_idx >= 0) {
          const uint4 raw = *(const device uint4*)(krow(s_idx) + d_half_off + dc_i);
          const thread T* bf = (const thread T*)&raw;
          half hv[8];
#pragma clang loop unroll(full)
          for (int i = 0; i < 8; ++i) hv[i] = half(float(bf[i]));
          out_v = *(const thread uint4*)hv;
        }
      }
      v_reg[it] = out_v;
    }
  };
  auto store_v = [&](threadgroup half* dst_vs) {
#pragma clang loop unroll(full)
    for (uint it = 0; it < V_ITERS; ++it) {
      const uint idx = tid + it * uint(NT);
      if (idx < V_VEC_TOTAL) {
        const int kr_i = int(idx >> 5);
        const int dc_i = int(idx & 31u) * 8;
        *(threadgroup uint4*)(dst_vs + kr_i * VD + dc_i) = v_reg[it];
      }
    }
  };

  constexpr int PV_STEPS = (BK / KS) * 2; // 32
  fetch_v(0);
  store_v(Vs0);
  threadgroup_barrier(metal::mem_flags::mem_threadgroup);

  metal::simdgroup_matrix<half, 8, 8> pf0, pf1;
  for (int step = 0; step < PV_STEPS; ++step) {
    const bool more_pv = (step + 1) < PV_STEPS;
    if (more_pv) fetch_v(step + 1);

    const int ks = step >> 1;
    const int half_d = step & 1;
    const int k_base = ks * KS;
    if (half_d == 0) {
      metal::simdgroup_load(pf0, p_base + 0 * BK + k_base, ulong(BK));
      metal::simdgroup_load(pf1, p_base + 8 * BK + k_base, ulong(BK));
    }
    if (metal::simd_any(sel[sb][k_base + int(lane & 7u)] >= 0)) {
      threadgroup half* cur_vs = ((step & 1) == 0) ? Vs0 : Vs1;
#pragma clang loop unroll(full)
      for (int d8 = 0; d8 < 8; ++d8) {
        metal::simdgroup_matrix<half, 8, 8> vf;
        metal::simdgroup_load(vf, cur_vs + qq * 64 + d8 * 8, ulong(VD));
        metal::simdgroup_multiply_accumulate(o_acc[0][half_d * 8 + d8], pf0, vf, o_acc[0][half_d * 8 + d8]);
        metal::simdgroup_multiply_accumulate(o_acc[1][half_d * 8 + d8], pf1, vf, o_acc[1][half_d * 8 + d8]);
      }
    }
    if (more_pv) {
      store_v(((step & 1) == 0) ? Vs1 : Vs0);
      threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
  }
}

threadgroup_barrier(metal::mem_flags::mem_threadgroup);
if (qq == 0 && c0 == 0) {
#pragma clang loop unroll(full)
  for (int h8 = 0; h8 < 2; ++h8) {
#pragma clang loop unroll(full)
    for (int rhalf = 0; rhalf < 2; ++rhalf) {
      red_sum[hgl * 4][h8 * 8 + rhalf * 4 + r0] = 1.0f / l_run[h8][rhalf];
    }
  }
}
threadgroup_barrier(metal::mem_flags::mem_threadgroup);

// ---- Epilogue: O / l, inverse-roped tail, grouped store
const int L = meta[7], G = meta[8];
const int hgr = H / G;
const float pos = float(meta[6] + l);
const int head = D - RD;
auto dst_of = [&](int h, int d) -> device OT* {
  return o + (size_t(h / hgr) * L + l) * size_t(hgr * D) + size_t(h % hgr) * D + d;
};

const int rh = int(lane >> 2);
const int pair = int(lane & 3u);
for (int h8 = 0; h8 < 2; ++h8) {
  const int h = hg_head0 + h8 * 8 + rh;
  const float inv_l = red_sum[hgl * 4][h8 * 8 + rh];
  for (int d8 = 0; d8 < 16; ++d8) {
    metal::simdgroup_store(o_acc[h8][d8], sg_box, ulong(8));
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    const int d_base = (d8 < 8) ? (qq * 64 + d8 * 8) : (256 + qq * 64 + (d8 - 8) * 8);
    const int d = d_base + pair * 2;
    float a = sg_box[rh * 8 + pair * 2] * inv_l;
    float bb = sg_box[rh * 8 + pair * 2 + 1] * inv_l;
    if (d >= head) {
      const float theta = pos * (1.0f / periods[(d - head) / 2]);
      const float cs = metal::fast::cos(theta), sn = metal::fast::sin(theta);
      const float ra = a * cs - bb * sn;
      bb = a * sn + bb * cs;
      a = ra;
    }
    *(device metal::vec<OT, 2>*)dst_of(h, d) = metal::vec<OT, 2>(OT(a), OT(bb));
    metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
  }
}
