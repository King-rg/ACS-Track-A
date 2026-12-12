// Windows single-thread cache residency and translation-footprint experiment.
#include "../../shared/bench.hpp"
#include <cpuid.h>
#include <immintrin.h>
#include <memory>

using bench::require;
struct alignas(64) Line { Line* next; };
static_assert(sizeof(Line) == 64);
constexpr int lines_per_page = 64;

void place(int cpu) {
    bench::pin(cpu);
    require(int(GetCurrentProcessorNumber()) == cpu, "thread placement mismatch");
}

uint64_t stamp() {
    unsigned aux;
    _mm_lfence();
    auto value = __rdtscp(&aux);
    _mm_lfence();
    return value;
}

double calibrate() {
    LARGE_INTEGER freq, before, after;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&before);
    auto start = stamp();
    do {
        QueryPerformanceCounter(&after);
    } while (after.QuadPart - before.QuadPart < freq.QuadPart / 5);
    auto stop = stamp();
    return 1e9 * (after.QuadPart - before.QuadPart) / freq.QuadPart / (stop - start);
}

[[gnu::noinline]] Line* walk(Line* line, size_t count) {
    for (size_t i = 0; i < count; ++i) line = line->next;
    asm volatile("" : "+r"(line) :: "memory");
    return line;
}

struct Config { bool spread; int pages; };
struct Pair { Config config; int rep; };
struct Release { void operator()(void* p) const { VirtualFree(p, 0, MEM_RELEASE); } };

void run_pair(const Pair& pair, const std::array<int,2>& cpus, double ns_per_tick,
              bool baseline, DWORD_PTR full_mask) {
    const auto [spread, pages] = pair.config;
    int rep = pair.rep;
    int source = cpus[rep % 2];
    size_t count = spread ? 2048 : size_t(pages) * lines_per_page;
    size_t bytes = size_t(pages) * 4096;
    // Reuse the identical virtual addresses for both arms. Decommit between
    // arms to discard the old mapping before the next source-only preparation.
    std::unique_ptr<void, Release> region(VirtualAlloc(nullptr, bytes, MEM_RESERVE, PAGE_READWRITE));
    require(bool(region), "reserve");
    uint64_t seed = 910003ULL + rep;
    std::mt19937_64 rng(seed);
    std::vector<size_t> slots(count);
    std::iota(slots.begin(), slots.end(), 0);
    std::shuffle(slots.begin(), slots.end(), rng);
    if (spread) {
        // Rotate within-page offsets, so sparse layouts use all 64 L1 sets.
        for (auto& slot : slots) {
            size_t page = slot % pages;
            size_t offset = (page + 17 * (slot / pages)) % lines_per_page;
            slot = page * lines_per_page + offset;
        }
    }
    std::array<int,3> order{0,1,2};
    for (int i=0; i<(rep/2)%6; ++i) std::next_permutation(order.begin(),order.end());
    auto measure = [&](int arm) {
        int condition = baseline ? order[arm] : (arm + rep / 2 + rep % 2) % 2;
        bool moved = condition == 1, unrestricted = condition == 2;
        int target = unrestricted ? -1 : (moved ? cpus[1 - rep % 2] : source);
        if (!unrestricted) place(source);
        GROUP_AFFINITY affinity{};
        require(GetThreadGroupAffinity(GetCurrentThread(), &affinity), "read affinity");
        if (unrestricted) require(affinity.Mask == full_mask, "default thread affinity restricted");
        auto* lines = static_cast<Line*>(VirtualAlloc(region.get(), bytes, MEM_COMMIT, PAGE_READWRITE));
        require(lines == region.get(), "commit");
        for (size_t i = 0; i < count; ++i)
            new (lines + slots[i]) Line{lines + slots[(i + 1) % count]};
        for (auto slot : slots) _mm_clflush(lines + slot);
        _mm_mfence();
        Line* first = lines + slots.front();
        int warm_start = GetCurrentProcessorNumber();
        require(walk(first, count * 3) == first, "warm ring did not close");
        int observed_source = GetCurrentProcessorNumber();
        if (!unrestricted) place(target);
        std::array<uint64_t,2> elapsed{};
        std::array<int,2> before{}, after{};
        for (int pass = 0; pass < 2; ++pass) {
            before[pass] = GetCurrentProcessorNumber();
            auto start = stamp();
            auto* last = walk(first, count);
            elapsed[pass] = stamp() - start;
            after[pass] = GetCurrentProcessorNumber();
            require(last == first && (unrestricted || (observed_source == source &&
                    before[pass] == target && after[pass] == target)), "failed run check");
        }
        require(VirtualFree(lines, bytes, MEM_DECOMMIT), "decommit");
        for (int pass = 0; pass < 2; ++pass) {
            double ns = elapsed[pass] * ns_per_tick;
            std::cout << (spread ? "pages" : "cache") << ',' << rep+1 << ',' << arm+1 << ','
                      << seed << ',' << observed_source << ',' << target << ',' << before[pass] << ','
                      << after[pass] << ',' << (unrestricted ? "default" : (moved ? "move" : "stay")) << ',' << pass+1 << ','
                      << count*64 << ',' << bytes << ',' << pages << ',' << count << ','
                      << elapsed[pass] << ',' << ns << ',' << ns/count << ',' << warm_start << ',' << affinity.Mask << '\n';
        }
    };
    for (int arm=0; arm<(baseline ? 3 : 2); ++arm) {
        if (!baseline) { measure(arm); continue; }
        // A fresh thread avoids inheriting a previous trial's pinned execution history.
        std::exception_ptr failure;
        std::thread worker([&] {
            try { measure(arm); } catch (...) { failure=std::current_exception(); }
        });
        worker.join();
        if (failure) std::rethrow_exception(failure);
    }
}

int main(int argc, char** argv) try {
    int reps = argc >= 2 ? std::stoi(argv[1]) : 24;
    bool baseline = argc == 3 && std::string(argv[2]) == "--baseline";
    require(!baseline || reps % 12 == 0, "balance six orders in both directions");
    DWORD_PTR full_mask=0, system_mask=0;
    require(GetProcessAffinityMask(GetCurrentProcess(),&full_mask,&system_mask), "read process mask");
    if (baseline) require(full_mask == system_mask, "process restricted");
    require(reps > 0 && reps % 4 == 0, "use a positive multiple of four repetitions");
    SYSTEM_INFO system; GetSystemInfo(&system);
    require(system.dwPageSize == 4096 && bench::cores.size() >= 2, "incompatible topology");
    std::array<int,2> cpus{bench::cores[0].ids.front(), bench::cores[1].ids.front()};
    for (int cpu : cpus) {
        place(cpu);
        unsigned a,b,c,d;
        __cpuid_count(0x1a, 0, a,b,c,d);
        require((a >> 24) == 0x40, "expected two physical Intel P-cores");
    }
    double scale = calibrate();
    if (baseline) {
        require(SetThreadAffinityMask(GetCurrentThread(),full_mask)!=0, "release launcher affinity");
        std::cerr << "Default-placement eligible processor mask: " << full_mask << '\n';
    }
    std::cerr << "Selected logical CPUs " << cpus[0] << " and " << cpus[1]
              << " from distinct physical cores; both verified P-cores. TSC ns/tick: "
              << std::setprecision(12) << scale << '\n';
    std::vector<Config> configs;
    for (int kib : {16,32,48,64,128,256,512,1024,1280,2048,4096,8192,16384,24576,32768,65536})
        configs.push_back({false,kib/4});
    for (int pages : {32,64,128,256,512,1024,2048}) configs.push_back({true,pages});
    std::cout << std::setprecision(12)
              << "experiment,rep,order,seed,source,target,cpu_before,cpu_after,placement,pass,active_bytes,mapped_bytes,pages,loads,tsc_ticks,elapsed_ns,ns_per_load,warm_start,initial_affinity_mask\n";
    std::mt19937_64 schedule(87491);
    // Randomize conditions within repetition blocks to spread thermal drift.
    for (int r = 0; r < reps; ++r) {
        std::shuffle(configs.begin(), configs.end(), schedule);
        for (auto config : configs) run_pair({config,r},cpus,scale,baseline,full_mask);
        std::cout.flush();
        std::cerr << "Finished repetition " << r+1 << '\n';
    }
    double end_scale = calibrate();
    std::cerr << "Final TSC ns/tick: " << end_scale << '\n';
    require(std::abs(end_scale/scale - 1) < 0.005, "TSC calibration drift");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
