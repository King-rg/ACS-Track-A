// Each checkpoint ends after the specified number of products on the same A and B.
// Buffer timestamps so output and checksum calculation are outside the timed path.
void measure_prefixes(const Case& c,int rep,int products) {
    Matrix a(c.m,c.k,c.n,c.density,c.band,13079+rep,false,true);
    const auto fn=kernel(c.csr,true,false);
    std::vector<double> elapsed(products);
    auto start=Clock::now();
    if (c.csr) a.convert();
    for (double& checkpoint:elapsed) {
        fn(a,0,c.m,c.tile);
        asm volatile(""::"r"(a.c.data()):"memory");
        checkpoint=seconds(start);
    }
    if (!c.csr) a.convert();
    const auto nnz=a.col.size();
    const double sum=std::accumulate(a.c.begin(),a.c.end(),0.0);
    const double ops=2.*c.n*(c.csr?double(nnz):double(c.m)*c.k);
    const double bytes=4.*(c.k*c.n+c.m*c.n)+(c.csr?8.*nnz+4.*(c.m+1):4.*c.m*c.k);
    for(int n=1;n<=products;++n) {
        std::cout<<rep<<",reuse,"<<c.m<<','<<c.k<<','<<c.n<<','<<c.density<<','<<nnz
            <<','<<(c.csr?"csr":"dense")<<",simd,1,"<<(c.band?"band":"random")<<",row,"
            <<c.tile<<','<<n<<','<<elapsed[n-1]<<','<<ops<<','<<bytes<<','<<a.conversion
            <<','<<sum<<','<<n<<','<<elapsed.front()<<'\n';
    }
}

void fine_sweep(const std::string& plan,int rep) {
    std::ifstream input(plan);
    require(bool(input),"cannot open benchmark design");
    std::string header;
    std::getline(input,header);
    struct Pair { Case spec; int products; };
    std::vector<Pair> pairs;
    Case c{};
    int products;
    while(input>>c.study>>c.m>>c.k>>c.n>>c.density>>c.simd>>c.threads>>c.band>>c.column>>c.tile>>products)
        pairs.push_back({c,products});
    require(input.eof() && !pairs.empty(),"invalid benchmark design");
    std::mt19937 order(83471+rep);
    std::vector<size_t> indices(pairs.size());
    std::iota(indices.begin(),indices.end(),0);
    std::shuffle(indices.begin(),indices.end(),order);
    std::cout<<"rep,study,m,k,n,density,nnz,format,isa,threads,pattern,b_layout,tile,loops,seconds,"
                "ops_per_product,modeled_bytes,conversion_s,checksum,products,first_product_s\n";
    bandwidth(rep,true);
    for (auto i:indices) {
        auto item=pairs[i];
        // Alternate the leading format per pair between repetitions.
        for (int position:{0,1}) {
            item.spec.csr=(i+rep+position)%2;
            if (item.spec.study=="reuse") measure_prefixes(item.spec,rep,item.products);
            else measure(item.spec,rep,true);
        }
    }
}
