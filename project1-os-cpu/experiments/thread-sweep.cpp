// Windows affinity and cache experiment. Each worker owns a private randomized ring.
#include "../../shared/bench.hpp"
#include <barrier>
#include <cpuid.h>
#include <memory>

using bench::require;
struct alignas(64) Node { Node* next; };
static_assert(sizeof(Node) == 64);
struct alignas(64) Result {
    int target=-1, first=-1, last=-1, changes=0;
    uint64_t eligible=0, visited=0, loads=0, cycles=0, seed=0;
    int64_t begin=0, end=0;
};
int64_t now() {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t.QuadPart;
}
[[gnu::noinline]] Node* chase(Node* p, size_t n) {
    for (size_t i=0; i<n; ++i) p=p->next;
    asm volatile("" : "+r"(p) :: "memory");
    return p;
}
enum Policy { spread, packed, automatic };
constexpr std::array names{"spread","packed","unpinned"};

void measure(int rep, int threads, int kib, Policy policy, int slot,
             int64_t frequency, DWORD_PTR full_mask) {
    const size_t nodes=size_t(kib)*1024/sizeof(Node);
    const size_t batch=2048;
    std::vector<Result> results(threads);
    int64_t start=0;
    std::barrier warming(threads);
    std::barrier timing(threads,[&]() noexcept { start=now(); });
    std::barrier finished(threads);
    std::vector<std::thread> workers;
    for (int w=0; w<threads; ++w) workers.emplace_back([&,w] {
        auto& r=results[w];
        if (policy!=automatic) {
            int core=((policy==spread ? w%6 : w/2)+rep)%6;
            int sibling=policy==spread ? w/6 : w%2;
            r.target=bench::cores[core].ids.at(sibling);
            bench::pin(r.target);
            unsigned a,b,c,d;
            __cpuid_count(0x1a,0,a,b,c,d);
            require((a>>24)==0x40,"expected P-core");
        }
        GROUP_AFFINITY affinity{};
        require(GetThreadGroupAffinity(GetCurrentThread(),&affinity),"thread affinity");
        r.eligible=affinity.Mask;
        require(r.eligible==(policy==automatic ? full_mask : DWORD_PTR(1)<<r.target),"eligible CPUs");
        std::unique_ptr<Node[]> ring(new Node[nodes]);
        std::vector<size_t> order(nodes);
        std::iota(order.begin(),order.end(),0);
        r.seed=9137ULL+rep*101+w;
        std::mt19937_64 random(r.seed);
        std::shuffle(order.begin(),order.end(),random);
        for (size_t j=0;j<nodes;++j) ring[order[j]].next=&ring[order[(j+1)%nodes]];
        Node* first=&ring[order[0]];
        warming.arrive_and_wait();
        require(chase(first,2*nodes)==first,"warm ring closure");
        timing.arrive_and_wait();
        const auto deadline=start+frequency*32/1000;
        const auto cycles=bench::thread_cycles();
        Node* cursor=first;
        r.last=r.first=GetCurrentProcessorNumber();
        r.visited=1ULL<<r.first;
        r.begin=now();
        do {
            cursor=chase(cursor,batch);
            r.loads+=batch;
            int cpu=GetCurrentProcessorNumber();
            r.visited|=1ULL<<cpu;
            r.changes+=(cpu!=r.last);
            r.last=cpu;
            r.end=now();
        } while (r.end<deadline);
        r.cycles=bench::thread_cycles()-cycles;
        finished.arrive_and_wait();
        require(cursor==&ring[order[r.loads%nodes]],"incorrect load count");
        require((r.visited & ~r.eligible)==0,"observed CPU outside mask");
    });
    for(auto& worker:workers) worker.join();
    for(int w=0;w<threads;++w) {
        const auto& r=results[w];
        std::cout<<rep+1<<','<<threads<<','<<kib<<','<<names[policy]<<','<<slot+1<<','<<w<<','
                 <<r.seed<<','<<r.target<<','<<r.eligible<<','<<r.first<<','<<r.last<<','<<r.visited<<','
                 <<r.changes<<','<<frequency<<','<<start<<','<<r.begin<<','<<r.end<<','<<r.loads<<','<<r.cycles<<'\n';
    }
}
int main() try {
    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);
    DWORD_PTR allowed=0,system=0;
    require(GetProcessAffinityMask(GetCurrentProcess(),&allowed,&system) && allowed==system,"process affinity");
    require(bench::cores.size()==14,"expected project laptop");
    for(auto& core:bench::cores) {
        std::cerr<<"core class "<<core.rank<<" CPUs";
        for(int id:core.ids) std::cerr<<' '<<id;
        std::cerr<<'\n';
    }
    std::cout<<"rep,threads,kib_per_thread,policy,slot,worker,seed,target,eligible_mask,cpu_first,cpu_last,observed_mask,observed_changes,qpc_hz,release_tick,begin_tick,end_tick,loads,thread_cycles\n";
    std::vector<std::pair<int,int>> cases;
    for (int n:{1,2,3,4,6,8,12})
        for (int kib:{16,256,512,768,1024,2048,8192}) cases.emplace_back(n,kib);
    std::mt19937_64 schedule(42061);
    for(int rep=0;rep<12;++rep) {
        std::shuffle(cases.begin(),cases.end(),schedule);
        for(auto [n,kib]:cases) {
            std::array<Policy,3> order{spread,packed,automatic};
            // Each policy occupies each slot equally often for every configuration.
            for(int i=0;i<(rep+n+kib/16)%6;++i) std::next_permutation(order.begin(),order.end());
            for(int slot=0;slot<3;++slot) measure(rep,n,kib,order[slot],slot,frequency.QuadPart,allowed);
        }
        std::cout.flush();
        std::cerr<<"Repetition "<<rep+1<<" complete\n";
    }
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
