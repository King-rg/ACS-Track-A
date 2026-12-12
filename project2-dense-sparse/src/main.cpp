#include "../../shared/bench.hpp"
#include <immintrin.h>
using namespace bench;
struct Matrix {
    int m,k,n;
    std::vector<float> a,b,bt,c,values;
    std::vector<int> row,col;
    double conversion=0;
    Matrix(int m,int k,int n,double density,bool band,uint64_t seed,
           bool build_csr=true,bool fractional_band=false):
        m(m),k(k),n(n),a(m*k),b(k*n),bt(k*n),c(m*n) {
        std::mt19937_64 rng(seed); std::bernoulli_distribution keep(density);
        std::uniform_real_distribution<float> val(-1,1);
        const int width=std::clamp(int(std::round(k*density)),1,k);
        for(int i=0;i<m;++i) {
            int row_width = fractional_band && band
                ? int(std::llround((i+1)*k*density)-std::llround(i*k*density)) : width;
            for(int t=0;t<k;++t) {
                bool use=band ? ((t-(i*k/m)+k)%k<row_width) : keep(rng);
                if(use) a[i*k+t]=val(rng);
            }
        }
        for(int t=0;t<k;++t) for(int j=0;j<n;++j) bt[j*k+t]=b[t*n+j]=val(rng);
        if (build_csr) convert();
    }
    void convert() {
        require(row.empty(),"CSR conversion requires fresh storage");
        auto start=Clock::now(); row.push_back(0);
        for(int i=0;i<m;++i) {
            for(int t=0;t<k;++t) if(float v=a[i*k+t];v!=0) {col.push_back(t);values.push_back(v);}
            row.push_back(int(col.size()));
        }
        conversion=seconds(start);
    }
};
template<bool Sparse,bool Simd,bool Column>
void product(Matrix& a,int lo,int hi,int tile) {
    for(int i=lo;i<hi;++i) {
        float* out=a.c.data()+i*a.n;
        std::fill_n(out,a.n,0.f);
        int begin=Sparse?a.row[i]:0, end=Sparse?a.row[i+1]:a.k;
        for(int j0=0;j0<a.n;j0+=tile) {
            int last=std::min(j0+tile,a.n);
            for(int q=begin;q<end;++q) {
                int t=Sparse?a.col[q]:q;
                float v=Sparse?a.values[q]:a.a[i*a.k+q];
                int j=j0;
                if constexpr(Simd) {
                    const auto vv=_mm256_set1_ps(v);
                    for(;j+8<=last;j+=8) {
                        __m256 rhs;
                        if constexpr(Column) {
                            auto idx=_mm256_setr_epi32(0,a.k,2*a.k,3*a.k,4*a.k,5*a.k,6*a.k,7*a.k);
                            rhs=_mm256_i32gather_ps(&a.bt[j*a.k+t],idx,4);
                        } else rhs=_mm256_loadu_ps(&a.b[t*a.n+j]);
                        _mm256_storeu_ps(out+j,_mm256_fmadd_ps(vv,rhs,_mm256_loadu_ps(out+j)));
                    }
                }
                for(;j<last;++j) out[j]+=v*(Column?a.bt[j*a.k+t]:a.b[t*a.n+j]);
            }
        }
    }
}
using Kernel=void(*)(Matrix&,int,int,int);
Kernel kernel(bool csr,bool simd,bool column) {
    static Kernel choices[2][2][2]={
        {{product<0,0,0>,product<0,0,1>},{product<0,1,0>,product<0,1,1>}},
        {{product<1,0,0>,product<1,0,1>},{product<1,1,0>,product<1,1,1>}}};
    return choices[csr][simd][column];
}
struct Case {
    std::string study; int m,k,n; double density;
    bool csr,simd; int threads; bool band=false,column=false; int tile=128;
};
#include "../tests/checks.hpp"
void measure(const Case& c,int rep,bool extended=false) {
    Matrix a(c.m,c.k,c.n,c.density,c.band,13079+rep,!extended,extended);
    Team team(c.threads); auto fn=kernel(c.csr,c.simd,c.column);
    auto call=[&]{team.run([&](int w){fn(a,w*c.m/c.threads,(w+1)*c.m/c.threads,c.tile);});};
    double first_product=0;
    if (extended) {
        auto first_start=Clock::now();
        if (c.csr) a.convert();
        call();
        first_product=seconds(first_start);
        if (!c.csr) a.convert();
    }
    call(); auto pilot=Clock::now(); call(); double probe=seconds(pilot);
    int loops=std::clamp(int(0.024/std::max(probe,1e-8)),1,2000);
    auto start=Clock::now(); for(int l=0;l<loops;++l) call(); double elapsed=seconds(start);
    double sum=std::accumulate(a.c.begin(),a.c.end(),0.0);
    size_t nnz=a.col.size();
    double bytes=4.*(c.k*c.n+c.m*c.n)+(c.csr?8.*nnz+4.*(c.m+1):4.*c.m*c.k);
    double ops=2.*c.n*(c.csr?double(nnz):double(c.m)*c.k);
    std::cout<<rep<<','<<c.study<<','<<c.m<<','<<c.k<<','<<c.n<<','<<c.density<<','<<nnz
        <<','<<(c.csr?"csr":"dense")<<','<<(c.simd?"simd":"scalar")<<','<<c.threads<<','
        <<(c.band?"band":"random")<<','<<(c.column?"column":"row")<<','<<c.tile<<','<<loops
        <<','<<elapsed<<','<<ops<<','<<bytes<<','<<a.conversion<<','<<sum;
    if (extended) std::cout<<",1,"<<first_product;
    std::cout<<'\n';
}
void bandwidth(int rep,bool extended=false) {
    const int size=1<<23, loops=6;
    std::vector<float>a(size,1),b(size,2),c(size);
    auto pass=[&]{ for(int j=0;j<size;j+=8) _mm256_storeu_ps(c.data()+j,
        _mm256_fmadd_ps(_mm256_loadu_ps(a.data()+j),_mm256_set1_ps(1.25f),_mm256_loadu_ps(b.data()+j)));
        asm volatile(""::"r"(c.data()):"memory"); };
    pass(); auto start=Clock::now(); for(int i=0;i<loops;++i) pass(); double elapsed=seconds(start);
    std::cout<<rep<<",bandwidth,1,1,"<<size<<",1,0,triad,simd,1,stream,row,8,"<<loops<<','
        <<elapsed<<','<<2.*size<<','<<12.*size<<",0,"<<c.back();
    if (extended) std::cout<<",1,0";
    std::cout<<'\n';
}
void run(int rep) {
    std::vector<Case> cases;
    for (double d : {.001,.01,.05,.10,.25,.50,.55,.60,.65,.70,.75,.80,.85,.90,.92,.94,.96,.98,.99,1.}) {
        for (bool csr : {false,true}) {
            cases.push_back({"density",384,384,384,d,csr,true,1});
            // A one-entry band already exceeds 0.1% at this matrix size.
            if (d >= .01)
                cases.push_back({"banded_density",384,384,384,d,csr,true,1,true});
        }
    }
    for(int t:thread_counts()) for(bool simd:{false,true}) for(bool csr:{false,true})
        cases.push_back({"scaling",512,512,512,.10,csr,simd,t});
    for(auto s:std::vector<std::array<int,3>>{{24,24,24},{96,96,96},{256,256,256},{512,512,512},{128,1024,2048},{64,1024,8192}})
        for(bool csr:{false,true}) cases.push_back({"working_set",s[0],s[1],s[2],.1,csr,true,1});
    for(bool csr:{false,true}) for(bool col:{false,true}) for(bool band:{false,true}) for(int tile:{32,128,512})
        cases.push_back({"layout",192,512,512,.10,csr,true,1,band,col,tile});
    std::mt19937 rng(6364+rep); std::shuffle(cases.begin(),cases.end(),rng);
    std::cout<<"rep,study,m,k,n,density,nnz,format,isa,threads,pattern,b_layout,tile,loops,seconds,ops_per_product,modeled_bytes,conversion_s,checksum\n";
    bandwidth(rep); for(const auto& c:cases) measure(c,rep);
}
#include "../experiments/fine-sweep.hpp"
int main(int argc,char** argv) {
    if (argc==4 && std::string(argv[1])=="fine-sweep") {
        try {
            pin(cores.front().ids.front());
            std::cout<<std::setprecision(12);
            fine_sweep(argv[2],std::stoi(argv[3]));
            return 0;
        } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
    }
    return entry(argc,argv,test,run);
}

