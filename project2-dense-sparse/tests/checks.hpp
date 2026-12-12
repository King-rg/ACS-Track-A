void test() {
    for(int seed=0;seed<8;++seed) for(double density:{0.,.16,1.}) {
        Matrix a(3+seed,13+seed,17+seed,density,seed%2 && density>0,seed);
        std::vector<double> ref(a.c.size());
        for(int i=0;i<a.m;++i) for(int j=0;j<a.n;++j) for(int t=0;t<a.k;++t)
            ref[i*a.n+j]+=double(a.a[i*a.k+t])*a.b[t*a.n+j];
        require(a.row.front()==0 && a.row.back()==int(a.col.size()),"CSR boundaries");
        for(bool csr:{false,true}) for(bool simd:{false,true}) for(bool column:{false,true}) {
            int n=std::min(4,int(cores.size())); Team team(n); auto fn=kernel(csr,simd,column);
            team.run([&](int w){fn(a,w*a.m/n,(w+1)*a.m/n,11);});
            for(size_t i=0;i<ref.size();++i)
                require(std::abs(a.c[i]-ref[i])<2e-5*(1+std::abs(ref[i])),"GEMM vs FP64 reference");
        }
    }
}

