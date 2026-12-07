// SPDX-FileCopyrightText: Copyright (c) 2023-2026 Sam Mish
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cinttypes>
#include <functional>

// FEMTO_SINGLE_THREADED replaces the thread pool with serial loops, for
// platforms without threads (e.g. webassembly builds without pthreads)
#ifndef FEMTO_SINGLE_THREADED
#include "misc/timer.hpp"
#include "misc/BS_thread_pool.hpp"
#endif

namespace femto {

namespace threadpool {

#ifdef FEMTO_SINGLE_THREADED

  void set_num_threads(uint32_t num_threads);

  template < typename callable >
  void parallel_for(uint32_t n, const callable & func) {
    for (uint32_t i = 0; i < n; i++) { func(i); }
  }

  template < typename callable >
  void block_parallel_for(uint32_t n, const callable & func, uint32_t /*num_blocks*/ = 0) {
    func(uint32_t(0), n);
  }

#else

  void set_num_threads(uint32_t num_threads);

  BS::thread_pool & bs_pool();  // created on first use

  template < typename callable >
  void parallel_for(uint32_t n, const callable & func) {
    if (n == 0) { return; }
    bs_pool().detach_loop<uint32_t>(0, n, func);
    bs_pool().wait();
  }

  // num_blocks: how many contiguous blocks [0, n) is split into, by default
  // one per thread; more blocks balance uneven per-index work
  template < typename callable >
  void block_parallel_for(uint32_t n, const callable & func, uint32_t num_blocks = 0) {
    if (n == 0) { return; }
    bs_pool().detach_blocks<uint32_t>(0, n, func, num_blocks);
    bs_pool().wait();
  }

#endif

}

}
