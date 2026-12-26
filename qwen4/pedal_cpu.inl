// Only CPU path 3 with four workers and a participating host may use
// tiled mode. Phase completion remains one publication per participant.
const int path = pedal::qwen4::pipeline();
const int mode = pedal::qwen4::four(n_, host_works_);
const bool tiled = (mode & 2) != 0;
const int vector_mode = mode == 3 ? pedal::qwen4::vector_mode() : 0;
const int decode = pedal::qwen4::decode_mode(mode);
pedal::qwen4::LaneTrace* trace = nullptr;
uint64_t trace_start = 0;
if (vector_mode == 3 && pedal::qwen4::trace_lanes()) {
    static thread_local pedal::qwen4::LaneTrace counters;
    trace = &counters;
    trace_start = __rdtsc();
}
auto gate = [&](int e, int g0, int g1) {
    auto& job = mjobs_[e];
    if (trace) trace->gate(job.blob, g0, g1);
    auto& sb = split_multi_[e];
    auto& dep = dep_[e];
    if ((job.nt == 1 && (decode & 1)) || (job.nt >= 2 && job.nt <= 5 && (decode & 2))) {
        float* ff[5];
        for (int t = 0; t < job.nt; ++t) ff[t] = sb.ff[t];
        strata::quant::avx2::pedal_gu_decode(job.blob, job.nact, job.nt, ff, g0, g1,
            narithmetic_ == NativeArithmetic::WindowInvariant);
    } else if ((vector_mode & 1) && job.nt == 1) {
        strata::quant::avx2::pedal_gu_packed(job.blob, job.nact[0], sb.ff[0], g0, g1);
    } else if (path >= 2 && job.nt == 1) {
        strata::quant::avx2::pedal_gu_slice(job.blob, job.nact[0], sb.ff[0], g0, g1);
    } else {
        float* ff[MAXT];
        for (int t = 0; t < job.nt; ++t) ff[t] = sb.ff[t];
        if (narithmetic_ == NativeArithmetic::WindowInvariant)
            native_gu_rows_invariant(*nfmt_, job.blob, job.nact, job.nt, ff, g0, g1);
        else
            native_gu_rows(*nfmt_, job.blob, job.nact, job.nt, ff, g0, g1);
    }
    // Acquire all slices before reading the full vector. Only the final
    // writer publishes its quantized copy, once per expert.
    if (dep.gu_left.fetch_sub(1, std::memory_order_acq_rel) == (tiled ? 2 : 1)) {
        for (int t = 0; t < job.nt; ++t) native_quant_h(*nfmt_, sb.ff[t], sb.hq[t]);
        // Tiled mode reserves one count during quantization. Zero only
        // becomes visible once every token's hidden vector is ready.
        if (tiled) dep.gu_left.store(0, std::memory_order_release);
        else dep.quant.store(2, std::memory_order_release);
    }
};
auto down = [&](int e, int d0, int d1) {
    auto& job = mjobs_[e];
    auto& sb = split_multi_[e];
    auto& dep = dep_[e];
    auto pending = [&] {
        return tiled ? dep.gu_left.load(std::memory_order_acquire) != 0
                     : dep.quant.load(std::memory_order_acquire) != 2;
    };
    if (pending()) {
        const uint64_t before = trace ? __rdtsc() : 0;
        const char* row = reinterpret_cast<const char*>(job.blob + 1114112 + d0 * 288);
        for (int k = 0; k < 2048; k += 64) _mm_prefetch(row + k, _MM_HINT_T0);
        // The host can participate here before reaching wait_done. Keep
        // the pool's stall protection even if a worker stops responding.
        unsigned spins = 0;
        std::chrono::steady_clock::time_point started{};
        while (pending()) {
            strata_cpu_pause();
            if (id >= 0 || (++spins & 1023u)) continue;
            const auto now = std::chrono::steady_clock::now();
            if (spins == 1024) started = now;
            if (now - started > kStall) {
                std::fprintf(stderr, "pedal-qwen4: stalled waiting for expert %d\n", e);
                diag(stderr);
                strata::core::release_gpu_waits(stderr);
                std::abort();
            }
        }
        if (trace) trace->waiting += __rdtsc() - before;
    }
    if (trace) trace->down += d1 - d0;
    if ((decode & 4) && job.nt == 1) {
        strata::quant::avx2::pedal_down_aligned(job.blob, sb.hq[0], job.out[0], d0, d1);
    } else if ((vector_mode & 2) && job.nt == 1) {
        strata::quant::avx2::pedal_down_pair(job.blob, sb.hq[0], job.out[0], d0, d1);
    } else if (path == 3 && job.nt == 1) {
        strata::quant::avx2::pedal_down_slice(job.blob, sb.hq[0], job.out[0], d0, d1);
    } else {
        const void* hq[MAXT];
        for (int t = 0; t < job.nt; ++t) hq[t] = sb.hq[t];
        if (narithmetic_ == NativeArithmetic::WindowInvariant)
            native_down_rows_invariant(*nfmt_, job.blob, hq, job.nt, job.out, d0, d1);
        else
            native_down_rows(*nfmt_, job.blob, hq, job.nt, job.out, d0, d1);
    }
};
if (tiled) {
    // quant[0] is exclusively a cursor here. All gate tasks are claimed
    // before the first down task, so no waiter can strand a producer.
    // Only row ownership changes, never the dot product or expert order.
    auto& cursor = dep_[0].quant;
    auto consume = [&]<int Pieces>() {
        const int per_phase = dep_nb_ * Pieces;
        for (;;) {
            const int task = cursor.fetch_add(1, std::memory_order_relaxed);
            if (task >= 2 * per_phase) break;
            const int index = task < per_phase ? task : task - per_phase;
            const int part = index % Pieces;
            const int first = pedal::qwen4::tile_cut<Pieces>(part);
            const int last = pedal::qwen4::tile_cut<Pieces>(part + 1);
            if (task < per_phase) gate(index / Pieces, first, last);
            else down(index / Pieces, 4 * first, 4 * last);
        }
    };
    switch (pedal::qwen4::tiles(mode)) {
        case 5: consume.template operator()<5>(); break;
        case 10: consume.template operator()<10>(); break;
        case 16: consume.template operator()<16>(); break;
        default: consume.template operator()<8>(); break;
    }
} else {
    const int lane = id < 0 ? n_ : id;
    const int lanes = n_ + int(host_works_);
    const int g0 = pedal::qwen4::cut(512, lane, lanes, 1);
    const int g1 = pedal::qwen4::cut(512, lane + 1, lanes, 1);
    const int d0 = pedal::qwen4::cut(2048, lane, lanes, 1);
    const int d1 = pedal::qwen4::cut(2048, lane + 1, lanes, 1);
    for (int e = 0; e < dep_nb_; ++e) gate(e, g0, g1);
    for (int e = 0; e < dep_nb_; ++e) down(e, d0, d1);
}
if (trace) trace->finish(id < 0 ? n_ : id, trace_start);
done_.fetch_add(1, std::memory_order_release);
