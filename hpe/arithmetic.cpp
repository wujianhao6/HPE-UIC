// Binary-renormalized arithmetic coder using 16-bit cumulative probabilities.
// The last CDF interval is an escape, followed by a signed 16-bit literal.
#include <algorithm>
#include <cstdint>
#include <string>
#include <stdexcept>
#include <pybind11/numpy.h>
namespace py = pybind11;
using Ints = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;
constexpr uint64_t HALF = 1ULL<<31, Q = HALF/2;

template<bool reading>
struct Arithmetic {
    uint64_t lo=0, hi=2*HALF-1, value=0;
    size_t pos=0, pending=0;
    std::string data;
    int read() {
        size_t p=pos++;
        return p/8<data.size() ? (uint8_t(data[p/8])>>(7-p%8))&1 : 0;
    }
    void put(int b) {
        if(!(pos%8)) data.push_back(0);
        data.back() |= b<<(7-pos%8);
        ++pos;
    }
    void emit(int b) {
        put(b);
        while(pending) {put(1-b);--pending;}
    }
    uint32_t rank() const {
        return ((value-lo+1)*65536-1)/(hi-lo+1);
    }
    void step(uint32_t a, uint32_t b) {
        if (a>=b || b>65536) throw std::runtime_error("invalid CDF");
        uint64_t span=hi-lo+1;
        hi=lo+((span*b)>>16)-1;
        lo+=(span*a)>>16;
        for(;;) {
            uint64_t shift;
            if(hi<HALF) {shift=0; if(!reading)emit(0);}
            else if(lo>=HALF) {shift=HALF; if(!reading)emit(1);}
            else if(lo>=Q && hi<3*Q) {shift=Q; if(!reading)++pending;}
            else break;
            lo=(lo-shift)*2;
            hi=(hi-shift)*2+1;
            if(reading) value=(value-shift)*2+read();
        }
    }
    void run(int32_t *symbols, Ints idx, Ints cdf, Ints lens, Ints offsets) {
        if(cdf.ndim()!=2 || lens.size()!=cdf.shape(0) || offsets.size()!=cdf.shape(0))
            throw std::runtime_error("invalid table dimensions");
        if(reading) for(int i=0;i<32;i++) value=value*2+read();
        for(py::ssize_t i=0;i<idx.size();i++) {
            int n=idx.data()[i];
            if(n<0 || n>=lens.size()) throw std::runtime_error("invalid table index");
            const auto *row=cdf.data()+n*cdf.shape(1);
            int count=lens.data()[n], off=offsets.data()[n];
            if(count<3 || count>cdf.shape(1) || row[0]!=0 || row[count-1]!=65536)
                throw std::runtime_error("invalid table range");
            int esc=count-2;
            int sym;
            if(reading) {
                int v=rank();
                sym=std::upper_bound(row,row+count,v)-row-1;
            } else {
                if(symbols[i]<-32768 || symbols[i]>32767) throw std::runtime_error("latent overflow");
                sym=symbols[i]-off;
                if(sym<0 || sym>=esc) sym=esc;
            }
            step(row[sym],row[sym+1]);
            if(sym==esc) {
                uint32_t raw=reading ? rank() : symbols[i]+32768;
                step(raw,raw+1);
                if(reading) symbols[i]=int(raw)-32768;
            } else if(reading) symbols[i]=sym+off;
        }
        if(!reading) {++pending;emit(lo>=Q);}
    }
};

PYBIND11_MODULE(_arithmetic, m) {
    m.def("encode",[](Ints x,Ints idx,Ints cdf,Ints lens,Ints offsets){
        if (x.size()!=idx.size()) throw std::runtime_error("inconsistent index length");
        Arithmetic<false> ar;
        ar.run(const_cast<int32_t*>(x.data()),idx,cdf,lens,offsets);
        return py::bytes(ar.data);
    });
    m.def("decode",[](py::bytes data,Ints idx,Ints cdf,Ints lens,Ints offsets){
        Arithmetic<true> ar;
        ar.data=std::string(data);
        Ints out(idx.size());
        ar.run(out.mutable_data(),idx,cdf,lens,offsets);
        return out;
    });
}
