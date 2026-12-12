#include "table.hpp"
using namespace bench;
#include "../tests/checks.hpp"
struct Case { int n,threads; bool striped; std::string kind; };
struct Op {uint64_t key; char action;};
struct alignas(64) Result {uint64_t hits=0, checksum=0, cycles=0;std::vector<long> ns;};
void measure(const Case& c,int rep) {
    Table table(c.n,c.striped);
    for(int i=0;i<c.n;++i) table.insert(i,i);
    int count=std::min(180000,c.n);
    if(c.kind=="lookup" || c.kind=="mixed" || c.kind=="hot") count=180000;
    std::mt19937_64 rng(19493+rep);
    std::vector<Op> ops;ops.reserve(count);
    std::vector<int> permutation(c.n);std::iota(permutation.begin(),permutation.end(),0);
    std::shuffle(permutation.begin(),permutation.end(),rng);
    for(int j=0;j<count;++j) {
        uint64_t key=rng()%c.n;char action='r';
        if(c.kind=="insert") {key=uint64_t(c.n)+permutation[j];action='i';}
        else if(c.kind=="erase" && j%5!=0){key=permutation[j];action='e';}
        else if(c.kind=="mixed"||c.kind=="hot"){if(c.kind=="hot")key=0;if(j%10>=7)action='w';}
        ops.push_back({key,action});
    }
    Team team(c.threads);std::vector<Result> results(c.threads);
    team.run([&](int w){
        results[w].ns.reserve(count/c.threads/64+2);uint64_t value;
        for(int j=0;j<1024;++j)table.find((j*193+w)%c.n,value);
    });
    auto start=Clock::now();
    team.run([&](int w){
        auto& r=results[w];
        uint64_t before=thread_cycles();
        for(int j=count*w/c.threads;j<count*(w+1)/c.threads;++j) {
            auto op=ops[j];uint64_t value=0;bool ok;
            bool sample=(j+rep*17)%64==0;Clock::time_point t;
            if(sample)t=Clock::now();
            switch(op.action) {
                case 'r': ok=table.find(op.key,value);break;
                case 'e': ok=table.erase(op.key);break;
                case 'i': ok=table.insert(op.key,op.key);break;
                default: table.insert(op.key,j,true);ok=true;
            }
            if(sample) r.ns.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count());
            r.hits+=ok;r.checksum+=value;
        }
        r.cycles=thread_cycles()-before;
    });
    double elapsed=seconds(start);std::vector<long> latency;uint64_t hits=0,checksum=0;
    uint64_t cycles=0;
    for(auto& r:results){hits+=r.hits;checksum+=r.checksum;cycles+=r.cycles;latency.insert(latency.end(),r.ns.begin(),r.ns.end());}
    if(c.kind!="erase") require(hits==uint64_t(count),"unexpected unsuccessful operation");
    if(c.kind=="insert"||c.kind=="erase") {
        uint64_t v;
        for(const auto& op:ops) if(op.action!='r') require(table.find(op.key,v)==(op.action=='i'),"incorrect final membership");
    }
    std::cout<<rep<<",table,"<<c.n<<','<<c.kind<<','<<(c.striped?"striped":"coarse")<<','<<c.threads<<','<<count<<','
        <<elapsed<<','<<percentile(latency,.95)<<','<<percentile(latency,.99)<<','<<latency.size()<<','<<hits<<','<<checksum<<','<<cycles<<'\n';
}
template<int Align> struct alignas(Align) Counter {std::atomic<uint64_t> x{0};};
template<int Align> void sharing(int threads,int rep) {
    const int per_worker=1000000;
    struct alignas(64) Group {Counter<Align> counters[8];};
    std::vector<Group> cells((threads+7)/8);Team team(threads);
    auto start=Clock::now();team.run([&](int w){for(int j=0;j<per_worker;++j)cells[w/8].counters[w%8].x.fetch_add(1,std::memory_order_relaxed);});
    double elapsed=seconds(start);uint64_t sum=0;for(int w=0;w<threads;++w)sum+=cells[w/8].counters[w%8].x.load();
    require(sum==uint64_t(threads)*per_worker,"atomic increment sum");
    std::cout<<rep<<",sharing,0,increments,"<<(Align==64?"padded":"packed")<<','<<threads<<','<<sum<<','<<elapsed<<",0,0,0,"<<sum<<','<<sum<<",0\n";
}
void run(int rep) {
    std::vector<Case> cases;
    for(int t:thread_counts()){
        for(int n:{10000,100000,1000000}) for(auto kind:{"lookup","insert","erase","mixed"})
            for(bool striped:{false,true}) cases.push_back({n,t,striped,kind});
        for(bool striped:{false,true}) cases.push_back({100000,t,striped,"hot"});
        cases.push_back({0,t,false,"sharing"});cases.push_back({0,t,true,"sharing"});
    }
    std::shuffle(cases.begin(),cases.end(),std::mt19937(7272+rep));
    std::cout<<"rep,study,keys,workload,strategy,threads,operations,seconds,p95_ns,p99_ns,latency_samples,successful,checksum,worker_thread_cycles\n";
    for(const auto& c:cases) {
        if(c.kind!="sharing")measure(c,rep);
        else if(c.striped)sharing<64>(c.threads,rep);else sharing<8>(c.threads,rep);
    }
}
#include "../experiments/fine-sweep.hpp"
int main(int argc,char** argv){
    if(argc==6 && std::string(argv[1])=="fine-sweep") {
        try { fine::run(argv[2],std::stoi(argv[3]),argv[4],argv[5]); return 0; }
        catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
    }
    return entry(argc,argv,test,run);
}

