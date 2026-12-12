#include "../../shared/bench.hpp"
#include <memory>
#ifndef _WIN32
#include <unistd.h>
#endif

using namespace bench;

struct alignas(64) Line { Line* next; };
struct alignas(4096) Page { std::array<Line,64> lines; };
static_assert(sizeof(Line)==64 && sizeof(Page)==4096);

struct Ring {
    std::unique_ptr<Page[]> pages;
    size_t page_count;
    Line* first = nullptr;
    size_t adjacent = 0;
    explicit Ring(size_t count) : pages(std::make_unique<Page[]>(count)), page_count(count) {
        require(count>0,"empty allocation");
    }

    void link(int width,uint64_t seed) {
        require(width>0 && width<=64 && 64%width==0,"invalid chunk width");
        std::mt19937_64 rng(seed);
        Line* previous=nullptr;
        adjacent=0;
        for(size_t p=0;p<page_count;++p) {
            std::array<int,64> groups;
            const int count=64/width;
            std::iota(groups.begin(),groups.begin()+count,0);
            std::shuffle(groups.begin(),groups.begin()+count,rng);
            for(int g=0;g<count;++g) {
                for(int j=0;j<width;++j) {
                    auto* current=&pages[p].lines[groups[g]*width+j];
                    if(previous) {
                        previous->next=current;
                        adjacent+=reinterpret_cast<uintptr_t>(current)==reinterpret_cast<uintptr_t>(previous)+64;
                    } else first=current;
                    previous=current;
                }
            }
        }
        previous->next=first;
    }
};

[[gnu::noinline]] Line* chase(Line* cursor,size_t loads) {
    for(size_t i=0;i<loads;++i) cursor=cursor->next;
    return cursor;
}

#include "../tests/checks.hpp"

void run(int rep) {
#ifdef _WIN32
    SYSTEM_INFO sys; GetSystemInfo(&sys);
    require(sys.dwPageSize==4096,"benchmark requires 4 KiB base pages");
#else
    require(sysconf(_SC_PAGESIZE)==4096,"benchmark requires 4 KiB base pages");
#endif
    std::array<int,10> sizes{16,32,64,512,1024,2048,4096,16384,32768,65536};
    std::mt19937_64 visit_rng(49341+rep);
    std::shuffle(sizes.begin(),sizes.end(),visit_rng);
    std::cout<<"rep,kib,chunk_lines,position,cpu,page_bytes,pages,lines,loads,seconds,thread_cycles,adjacent_edges,seed,closed\n";
    for(int kib:sizes) {
        Ring ring(kib/4);
        const size_t lines=ring.page_count*64;
        const uint64_t seed=uint64_t(kib)*100003+rep;
        // In each block of four repetitions every width takes each slot once.
        std::array<int,4> widths{1,4,16,64};
        std::mt19937_64 base_order(uint64_t(kib)*37+(rep-1)/4);
        std::shuffle(widths.begin(),widths.end(),base_order);
        std::rotate(widths.begin(),widths.begin()+(rep-1)%4,widths.end());
        for(size_t position=0;position<widths.size();++position) {
            int width=widths[position];
            ring.link(width,seed);
            Line* cursor=chase(ring.first,lines*2);
            require(cursor==ring.first,"warm cycle did not close");
            const size_t loads=8ULL<<20;
            uint64_t before=thread_cycles();
            auto start=Clock::now();
            cursor=chase(cursor,loads);
            asm volatile("" : "+r"(cursor) :: "memory");
            double elapsed=seconds(start);
            uint64_t charged=thread_cycles()-before;
            require(cursor==ring.first,"measured cycle did not close");
            std::cout<<rep<<','<<kib<<','<<width<<','<<position+1<<','<<cores[0].ids[0]
                     <<",4096,"<<ring.page_count<<','<<lines<<','<<loads<<','<<elapsed
                     <<','<<charged<<','<<ring.adjacent<<','<<seed<<",1\n";
        }
    }
}
int main(int argc,char** argv) {return entry(argc,argv,test,run);}
