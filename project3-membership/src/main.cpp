#include "filters.hpp"
#include "latency.hpp"
using namespace bench;
#include "../tests/checks.hpp"
std::vector<uint64_t> make_keys(int n,int rep) {
    std::vector<uint64_t> v(n); for(int i=0;i<n;++i) v[i]=mix(uint64_t(i)^(uint64_t(rep+1)<<48));
    return v;
}
uint64_t negative(uint64_t i,int rep){return mix((1ULL<<63)^i^(uint64_t(rep+1)<<48));}
struct Config {
    std::string kind;
    int n,width;
    double target,load;
    bool updates;
    bool fine=false, all_shares=false;
};
template<class Filter>
void query(const Filter& f,const Config& c,int rep,const std::vector<uint64_t>& members,double build,int attempts,uint64_t failed,uint64_t evictions,double occupancy) {
    static const LatencyClock timer;
    size_t missed=0; for(auto k:members) missed+=!f.has(k); require(!missed,"false negative after build");
    const int trials=c.fine ? 5000000 : 1000000;
    const int batch=c.fine ? 1000000 : 250000;
    const int interval=c.fine ? 8 : 17;
    int fp=0;for(int i=0;i<trials;++i) fp+=f.has(negative(i,rep));
    std::vector<int> shares{0,50,90};
    if(c.fine) {
        shares={90};
        if(c.all_shares) {
            shares.resize(101);
            std::iota(shares.begin(),shares.end(),0);
        }
    }
    std::mt19937 rng(rep+72);std::shuffle(shares.begin(),shares.end(),rng);
    for(int share:shares) {
        std::vector<uint64_t> keys(batch);
        std::mt19937_64 gen(rep+31893+share);
        for(int i=0;i<batch;++i) keys[i]=i<batch*share/100 ? negative(trials+gen()%2000000,rep) : members[gen()%members.size()];
        std::shuffle(keys.begin(),keys.end(),gen);
        uint64_t hits=0; auto start=Clock::now();
        for(auto k:keys) hits+=f.has(k);
        double elapsed=seconds(start);
        // Separate pass keeps per-query timestamps out of batch throughput.
        std::vector<long> latency; latency.reserve(batch/interval+1); int check=0;
        for(int i=0;i<batch;i+=interval) {
            auto t=timer.now();bool yes=f.has(keys[i]); asm volatile(""::"r"(yes):"memory");
            auto end=timer.now();latency.push_back(timer.duration(t,end));check+=yes;
        }
        require(share || hits==keys.size(),"positive lookup failure");
        std::cout<<rep<<",lookup,"<<c.kind<<','<<c.n<<','<<members.size()<<','<<c.width<<','<<c.target<<','<<occupancy<<','<<f.bytes()<<','
            <<fp<<','<<trials<<','<<share<<','<<batch<<','<<elapsed<<','<<percentile(latency,.95)<<','<<percentile(latency,.99)<<','
            <<build<<','<<attempts<<','<<failed<<','<<evictions<<','<<hits<<','<<check<<','<<c.load<<','
            <<timer.name()<<','<<timer.ticks_per_ns<<','<<timer.empty_median_ns;
        if(c.fine) std::cout<<','<<latency.size();
        std::cout<<'\n';
    }
}
void measure(const Config& c,int rep) {
    auto keys=make_keys(c.n,rep);auto t=Clock::now();
    if(c.kind=="bloom") {
        Bloom f(c.n,c.target);for(auto k:keys) f.add(k);double build=seconds(t);
        query(f,c,rep,keys,build,1,0,0,0);return;
    }
    if(c.kind=="xor") {
        Xor f(keys,c.width);double build=seconds(t);
        query(f,c,rep,keys,build,f.attempts,0,0,0);return;
    }
    Cuckoo f(c.n,c.load,c.width);std::vector<uint64_t> accepted;accepted.reserve(c.n);
    const int split=int(.95*c.n);uint64_t start_evictions=0, failures_before=0;
    Clock::time_point last;
    for(int i=0;i<c.n;++i) {
        if(i==split) {start_evictions=f.evictions;failures_before=i-accepted.size();last=Clock::now();}
        if(f.add(keys[i])) accepted.push_back(keys[i]);
    }
    double window=seconds(last),build=seconds(t);
    size_t failed=keys.size()-accepted.size();double occupancy=double(accepted.size())/f.capacity();
    if(!c.updates) {query(f,c,rep,accepted,build,1,failed,f.evictions,occupancy);return;}
    for(auto k:accepted) require(f.has(k),"failed insertion corrupted existing key");
    auto row=[&](const char* op,size_t ops,double elapsed,size_t failures,uint64_t evictions) {
        std::cout<<rep<<','<<op<<",cuckoo,"<<c.n<<','<<accepted.size()<<','<<c.width<<",0,"<<occupancy<<','<<f.bytes()
            <<",0,0,0,"<<ops<<','<<elapsed<<",0,0,"<<build<<",1,"<<failures<<','<<evictions<<",0,0,"<<c.load<<",none,0,0";
        if(c.fine) std::cout<<",0";
        std::cout<<'\n';
    };
    row("insert_window",c.n-split,window,failed-failures_before,f.evictions-start_evictions);
    std::shuffle(accepted.begin(),accepted.end(),std::mt19937(rep+99));
    size_t remove=accepted.size()/20,missed=0; t=Clock::now();
    for(size_t i=0;i<remove;++i) missed+=!f.erase(accepted[i]);
    double elapsed=seconds(t); require(!missed,"delete missed accepted key"); row("delete_window",remove,elapsed,missed,0);
    for(size_t i=remove;i<accepted.size();++i) require(f.has(accepted[i]),"delete lost live key");
}
void run_cases(std::vector<Config>& cases,int rep,bool fine) {
    std::shuffle(cases.begin(),cases.end(),std::mt19937(1990+rep));
    std::cout<<"rep,study,filter,requested,admitted,width,target_fpr,achieved_load,table_bytes,false_positives,negative_trials,negative_pct,operations,seconds,p95_ns,p99_ns,build_s,build_attempts,failures,evictions,hits,sampled_hits,requested_load,tail_timer,ticks_per_ns,empty_median_ns";
    if(fine) std::cout<<",tail_samples";
    std::cout<<'\n';
    for(const auto& c:cases) measure(c,rep);
}
void run(int rep) {
    std::vector<Config> cases;
    for(int n:{100000,1000000,5000000}) {
        for(double fpr:{.05,.01,.001}) if(n==1000000||fpr==.01) cases.push_back({"bloom",n,0,fpr,0,false});
        for(auto kind:{"xor","cuckoo"}) for(int w:{8,12,16}) if(n==1000000||w==12) cases.push_back({kind,n,w,0,.9,false});
    }
    for(double load:{.50,.80,.90,.95,.98}) cases.push_back({"cuckoo",200000,12,0,load,true});
    run_cases(cases,rep,false);
}
int main(int argc,char** argv) {
    if(argc==4 && std::string(argv[1])=="fine-sweep") {
        try {
            pin(cores.front().ids.front());
            std::ifstream plan(argv[2]);
            require(bool(plan),"open sweep design");
            std::string header;
            std::getline(plan,header);
            std::vector<Config> cases;
            Config c{};
            c.fine=true;
            while(plan>>c.kind>>c.n>>c.width>>c.target>>c.load>>c.updates>>c.all_shares)
                cases.push_back(c);
            require(plan.eof() && !cases.empty(),"read sweep design");
            std::cout<<std::setprecision(12);
            run_cases(cases,std::stoi(argv[3]),true);
            return 0;
        } catch(const std::exception& e) {
            std::cerr<<e.what()<<'\n';
            return 1;
        }
    }
    return entry(argc,argv,test,run);
}

